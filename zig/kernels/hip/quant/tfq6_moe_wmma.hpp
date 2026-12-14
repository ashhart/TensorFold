#pragma once

// TensorFold TFQ v6 wave32 INT8 WMMA MoE kernels for RDNA 3/3.5 (gfx11) and RDNA 4 (gfx12).
// Exact int32 accumulation per 128-col block preserves bit-exact parity with scalar tfq6_a8_step.

#include "quant/tfq6_common.hpp"

namespace tf {
namespace rocm {

#if defined(__GFX11__) || defined(__GFX12__)

typedef int tfq6_i32x8 __attribute__((ext_vector_type(8)));
#if defined(__GFX11__)
typedef int tfq6_i32x4 __attribute__((ext_vector_type(4)));
using Tfq6WmmaFrag = tfq6_i32x4;
#else
typedef int tfq6_i32x2 __attribute__((ext_vector_type(2)));
using Tfq6WmmaFrag = tfq6_i32x2;
#endif

static constexpr uint32_t TFQ6_WMMA_A8_STRIDE = 36u;

template <uint32_t BM>
union Tfq6WmmaDownSm {
    struct {
        alignas(16) uint32_t a8[BM][TFQ6_WMMA_A8_STRIDE];
        alignas(16) float xsc[BM];
    } s;
    alignas(16) float y[16][128];
};

template <uint32_t BM>
union Tfq6WmmaGuSm {
    struct {
        alignas(16) uint32_t a8[BM][TFQ6_WMMA_A8_STRIDE];
        alignas(16) float xsc[BM];
    } s;
    struct {
        alignas(16) float g[16][128];
        alignas(16) float u[16][128];
    } y;
};

__device__ __forceinline__ uint32_t tfq6_wmma_c_row(uint32_t lane, uint32_t i) {
#if defined(__GFX11__)
    return i * 2u + (lane >> 4);
#else
    return (lane >> 4) * 8u + i;
#endif
}

__device__ __forceinline__ Tfq6WmmaFrag tfq6_wmma_pack_b(uint32_t pk_lo, uint32_t pk_hi, uint32_t lane) {
    const bool hi = (lane & 8u) != 0u;
#if defined(__GFX11__)
    const int base = static_cast<int>((lane & 7u) * 4u);
    tfq6_i32x4 b;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t vl = __shfl(pk_lo, base + t, 32);
        const uint32_t vh = __shfl(pk_hi, base + t, 32);
        b[t] = static_cast<int32_t>(hi ? vh : vl);
    }
    return b;
#else
    const int base = static_cast<int>((lane & 7u) * 4u + ((lane >> 4) * 2u));
    tfq6_i32x2 b;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t vl = __shfl(pk_lo, base + t, 32);
        const uint32_t vh = __shfl(pk_hi, base + t, 32);
        b[t] = static_cast<int32_t>(hi ? vh : vl);
    }
    return b;
#endif
}

__device__ __forceinline__ Tfq6WmmaFrag tfq6_wmma_load_a(const uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE], uint32_t row,
                                                         uint32_t jcol, uint32_t lane) {
#if defined(__GFX11__)
    (void)lane;
    return *reinterpret_cast<const tfq6_i32x4*>(&a8[row][jcol]);
#else
    return *reinterpret_cast<const tfq6_i32x2*>(&a8[row][jcol + (lane >> 4) * 2u]);
#endif
}

__device__ __forceinline__ tfq6_i32x8 tfq6_wmma_i8(Tfq6WmmaFrag a, Tfq6WmmaFrag b, tfq6_i32x8 c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ void tfq6_wmma_stage_row(const void* __restrict__ x_in, uint64_t x_base, uint32_t col,
                                                    uint32_t in_f32, const uint16_t* __restrict__ su_sv,
                                                    uint32_t su_off, bool use_su,
                                                    uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE], float* xsc, uint32_t slot,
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

template <int RATE_KIND, uint32_t TM>
__device__ __forceinline__ void tfq6_wmma_block_dot(const uint32_t* __restrict__ row_w, uint32_t bc,
                                                    const Tfq6LaneDesc& d,
                                                    const uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE], uint32_t nb,
                                                    uint32_t warp, uint32_t lane, tfq6_i32x8 (&c)[TM]) {
    const uint32_t tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint64_t tw_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * tw_n;
    const uint32_t* tile_p =
        row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(tw_n) << 6) + static_cast<uint64_t>(warp) * tw_n;
    const uint32_t r_lane = lane & 15u;

#pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm) c[tm] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (uint32_t b4 = 0u; b4 < 2u; ++b4) {
        uint32_t w0[4], w1[4];
        tfq6_load_tile4<RATE_KIND>(tile_p + static_cast<uint64_t>(b4 * 4u) * tw_step, tw_step, tw_n, lane, w0, w1);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t pk_lo, pk_hi;
            tfq6_decode_loaded_i8<RATE_KIND>(w0[j], w1[j], d, lane, pk_lo, pk_hi);
            const Tfq6WmmaFrag b_frag = tfq6_wmma_pack_b(pk_lo, pk_hi, lane);
            const uint32_t jcol = (b4 * 4u + j) * 4u;
#pragma unroll
            for (uint32_t tm = 0u; tm < TM; ++tm) {
                if (tm == 0u || tm * 16u < nb) {
                    const uint32_t a_row = (tm * 16u + r_lane < nb) ? (tm * 16u + r_lane) : 0u;
                    const Tfq6WmmaFrag a_frag = tfq6_wmma_load_a(a8, a_row, jcol, lane);
                    c[tm] = tfq6_wmma_i8(a_frag, b_frag, c[tm]);
                }
            }
        }
    }
}

template <uint32_t TM>
__device__ __forceinline__ void tfq6_wmma_step_raw(const uint32_t* __restrict__ row_w,
                                                   const uint16_t* __restrict__ row_sc, uint32_t bc, uint32_t rate_x2,
                                                   const Tfq6LaneDesc& d, const uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE],
                                                   uint32_t nb, uint32_t warp, uint32_t lane, tfq6_i32x8 (&c)[TM],
                                                   float& fsc_out) {
    fsc_out = tfq6_half_to_f32(row_sc[bc]) * d.unit;
    if (rate_x2 == 9u) tfq6_wmma_block_dot<1, TM>(row_w, bc, d, a8, nb, warp, lane, c);
    else if (rate_x2 <= 8u) tfq6_wmma_block_dot<0, TM>(row_w, bc, d, a8, nb, warp, lane, c);
    else tfq6_wmma_block_dot<2, TM>(row_w, bc, d, a8, nb, warp, lane, c);
}

template <uint32_t TM>
__device__ __forceinline__ void tfq6_wmma_accum(const tfq6_i32x8 (&c)[TM], float fsc, const float* xsc, uint32_t nb,
                                                uint32_t lane, float (&acc)[TM][8]) {
#pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm) {
        if (tm == 0u || tm * 16u < nb) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t row = tm * 16u + tfq6_wmma_c_row(lane, i);
                if (row < nb) acc[tm][i] = fmaf(static_cast<float>(c[tm][i]), fsc * xsc[row], acc[tm][i]);
            }
        }
    }
}

template <uint32_t TM>
__device__ __forceinline__ void tfq6_wmma_step(const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
                                               uint32_t bc, uint32_t rate_x2, const Tfq6LaneDesc& d,
                                               const uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE], const float* xsc, uint32_t nb,
                                               uint32_t warp, uint32_t lane, float (&acc)[TM][8]) {
    tfq6_i32x8 c[TM];
    float fsc;
    tfq6_wmma_step_raw<TM>(row_w, row_sc, bc, rate_x2, d, a8, nb, warp, lane, c, fsc);
    tfq6_wmma_accum<TM>(c, fsc, xsc, nb, lane, acc);
}

template <uint32_t BM>
__device__ __forceinline__ void tfq6_wmma_proj_strip(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, const uint16_t* __restrict__ su_sv,
    uint32_t su_off, bool use_su, const void* __restrict__ x_in, uint32_t x_stride, uint32_t in_f32,
    const uint32_t* s_src, uint32_t nbc, uint32_t rate_x2, uint32_t nb, uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE],
    float* xsc, uint32_t warp, uint32_t lane, float (&acc)[BM / 16u][8]) {
    constexpr uint32_t TM = BM / 16u;
    const Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
#pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm)
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[tm][i] = 0.0f;

    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        const uint32_t col = bc * 128u + lane * 4u;
        for (uint32_t m = warp; m < nb; m += 8u) {
            tfq6_wmma_stage_row(x_in, static_cast<uint64_t>(s_src[m]) * x_stride, col, in_f32, su_sv, su_off, use_su,
                                a8, xsc, m, lane);
        }
        __syncthreads();
        tfq6_wmma_step<TM>(row_w, row_sc, bc, rate_x2, d, a8, xsc, nb, warp, lane, acc);
        if (bc + 1u < nbc) __syncthreads();
    }
}

template <uint32_t BM = 32u>
__device__ __forceinline__ void tfq6_moe_gu_a8_wmma_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags) {
    static_assert((BM & 15u) == 0u && BM >= 16u && BM <= 64u, "BM must be 16, 32, 48, or 64");
    constexpr uint32_t TM = BM / 16u;
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u || x_div == 0u || act_mode > 2u ||
        (act_mode == 2u && (!(param0 > 0.0f) || !(param1 > 0.0f)))) {
        __builtin_trap();
    }
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ Tfq6WmmaGuSm<BM> sm;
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
    const uint32_t out_col = warp * 16u + (lane & 15u);

    for (uint32_t m0 = 0u; m0 < nrows; m0 += BM) {
        const uint32_t nb = (nrows - m0 < BM) ? (nrows - m0) : BM;
        if (m0 > 0u) {
            if (tid < nb) {
                const uint32_t pair = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
                s_dst[tid] = pair;
                s_src[tid] = pair / x_div;
            }
            __syncthreads();
        }

        float g_acc[TM][8], u_acc[TM][8];
        const Tfq6LaneDesc gd = tfq6_make_lane_desc(s_em.gate_rate_x2, lane);
        const Tfq6LaneDesc ud = tfq6_make_lane_desc(s_em.up_rate_x2, lane);
#pragma unroll
        for (uint32_t tm = 0u; tm < TM; ++tm)
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                g_acc[tm][i] = 0.0f;
                u_acc[tm][i] = 0.0f;
            }
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            const uint32_t col = bc * 128u + lane * 4u;
#pragma unroll 1
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p == 0u || !same_su) {
                    if (p == 1u) __syncthreads();
                    const uint32_t su_off = (p == 0u) ? s_em.gate_su_off : s_em.up_su_off;
                    const bool use_su = (p == 0u) ? g_su : u_su;
                    for (uint32_t m = warp; m < nb; m += 8u) {
                        tfq6_wmma_stage_row(x, static_cast<uint64_t>(s_src[m]) * x_stride, col, in_f32, su_sv, su_off,
                                            use_su, sm.s.a8, sm.s.xsc, m, lane);
                    }
                    __syncthreads();
                }
                tfq6_i32x8 c[TM];
                float fsc;
                tfq6_wmma_step_raw<TM>(p == 0u ? g_rw : u_rw, p == 0u ? g_sc : u_sc, bc,
                                       p == 0u ? s_em.gate_rate_x2 : s_em.up_rate_x2, p == 0u ? gd : ud, sm.s.a8, nb,
                                       warp, lane, c, fsc);
                if (p == 0u) tfq6_wmma_accum<TM>(c, fsc, sm.s.xsc, nb, lane, g_acc);
                else tfq6_wmma_accum<TM>(c, fsc, sm.s.xsc, nb, lane, u_acc);
            }
            if (bc + 1u < nbc) __syncthreads();
        }

        // Flush 16 rows at a time through shared memory to run exact FWHT128 + sv + activation.
        for (uint32_t tm = 0u; tm < TM; ++tm) {
            if (tm * 16u >= nb) break;
            const uint32_t tile_rows = (nb - tm * 16u < 16u) ? (nb - tm * 16u) : 16u;
            __syncthreads();
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t r_loc = tfq6_wmma_c_row(lane, i);
                if (r_loc < tile_rows) {
                    sm.y.g[r_loc][out_col] = g_acc[tm][i];
                    sm.y.u[r_loc][out_col] = u_acc[tm][i];
                }
            }
            __syncthreads();
            const uint32_t col = br * 128u + lane * 4u;
            for (uint32_t r = warp; r < tile_rows; r += 8u) {
                float4 vg = *reinterpret_cast<const float4*>(sm.y.g[r] + lane * 4u);
                float4 vu = *reinterpret_cast<const float4*>(sm.y.u[r] + lane * 4u);
                tfq6_fwht128_simd4(vg, lane);
                tfq6_fwht128_simd4(vu, lane);
                vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, g_sv);
                vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, u_sv);
                const float4 va = tfq6_activate4(vg, vu, act_mode, param0, param1);
                tfq6_store4_y(act_out, static_cast<uint64_t>(s_dst[tm * 16u + r]) * inter, col, va, out_f32);
            }
        }
        if (m0 + BM < nrows) __syncthreads();
    }
}

template <uint32_t BM = 32u>
__device__ __forceinline__ void tfq6_moe_down_a8_wmma_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in, const int32_t* __restrict__ items,
    const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t flags) {
    static_assert((BM & 15u) == 0u && BM >= 16u && BM <= 64u, "BM must be 16, 32, 48, or 64");
    constexpr uint32_t TM = BM / 16u;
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

    __shared__ Tfq6WmmaDownSm<BM> sm;
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_pair[BM];
    if (tid == 0u) s_em = metas[eid];
    if (tid < (nrows < BM ? nrows : BM))
        s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(tid)]);
    __syncthreads();
    if (s_em.down_rate_x2 < 3u || s_em.down_rate_x2 > 12u) __builtin_trap();

    const uint32_t nbc = inter >> 7;
    const bool d_su = (s_em.flags & 16u) != 0u, d_sv = (s_em.flags & 32u) != 0u;
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t out_col = warp * 16u + (lane & 15u);

    for (uint32_t m0 = 0u; m0 < nrows; m0 += BM) {
        const uint32_t nb = (nrows - m0 < BM) ? (nrows - m0) : BM;
        if (m0 > 0u) {
            if (tid < nb) s_pair[tid] = static_cast<uint32_t>(members[first + static_cast<int32_t>(m0 + tid)]);
            __syncthreads();
        }

        float acc[TM][8];
        tfq6_wmma_proj_strip<BM>(d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, in_f32, s_pair, nbc,
                                 s_em.down_rate_x2, nb, sm.s.a8, sm.s.xsc, warp, lane, acc);

        for (uint32_t tm = 0u; tm < TM; ++tm) {
            if (tm * 16u >= nb) break;
            const uint32_t tile_rows = (nb - tm * 16u < 16u) ? (nb - tm * 16u) : 16u;
            __syncthreads();
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t r_loc = tfq6_wmma_c_row(lane, i);
                if (r_loc < tile_rows) sm.y[r_loc][out_col] = acc[tm][i];
            }
            __syncthreads();
            const uint32_t col = br * 128u + lane * 4u;
            for (uint32_t r = warp; r < tile_rows; r += 8u) {
                float4 vy = *reinterpret_cast<const float4*>(sm.y[r] + lane * 4u);
                tfq6_fwht128_simd4(vy, lane);
                vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, d_sv);
                tfq6_store4_y(y_out, static_cast<uint64_t>(s_pair[tm * 16u + r]) * dims, col, vy, out_f32);
            }
        }
        if (m0 + BM < nrows) __syncthreads();
    }
}

#endif  // defined(__GFX11__) || defined(__GFX12__)

}  // namespace rocm
}  // namespace tf
