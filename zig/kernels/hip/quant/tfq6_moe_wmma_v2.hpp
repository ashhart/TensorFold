#pragma once

// TensorFold TFQ v6 wave32 fused INT8 WMMA MoE kernels for RDNA 3/3.5 (gfx11) and RDNA 4 (gfx12).
// Pre-quantizes gate/up activations once per routed slot, fuses down A8 quantization into the gate/up epilogue,
// and tiles 64 or 128 rows across 2x8 waves (512 threads) with LDS B staging to preserve 0-bit scalar parity.

#include "quant/tfq6_moe_wmma.hpp"

namespace tf {
namespace rocm {

#if defined(__GFX11__) || defined(__GFX12__)

// On gfx1151 two 64-row panels reuse each decoded weight tile. Other chips keep the single-panel layout.
#if defined(__gfx1151__)
static constexpr bool TFQ6_WMMA_V2_PAD = true;
#else
static constexpr bool TFQ6_WMMA_V2_PAD = false;
#endif

static constexpr uint32_t TFQ6_WMMA_V2_BM = TFQ6_WMMA_V2_PAD ? 128u : 64u;
static constexpr uint32_t TFQ6_WMMA_V2_ROWS = TFQ6_WMMA_V2_PAD ? 32u : 16u;

union Tfq6WmmaV2GuSm {
    struct {
        alignas(16) uint32_t a8[TFQ6_WMMA_V2_BM][TFQ6_WMMA_A8_STRIDE];
        alignas(16) uint32_t b_sm[8][8][16][4];
        alignas(16) float xsc[TFQ6_WMMA_V2_BM];
    } s;
    struct {
        alignas(16) float g[TFQ6_WMMA_V2_ROWS][128];
        alignas(16) float u[TFQ6_WMMA_V2_ROWS][128];
    } y;
};

union Tfq6WmmaV2DownSm {
    struct {
        alignas(16) uint32_t a8[TFQ6_WMMA_V2_BM][TFQ6_WMMA_A8_STRIDE];
        alignas(16) uint32_t b_sm[8][8][16][4];
        alignas(16) float xsc[TFQ6_WMMA_V2_BM];
    } s;
    alignas(16) float y[TFQ6_WMMA_V2_ROWS][128];
};

// Four threads copy one 128-byte row. Fill the tail from row zero with zero scale; only live rows are stored.
template <typename Shared>
__device__ __forceinline__ void tfq6_wmma_v2_stage_a(Shared& sm, const uint32_t* a8, const float* xsc,
                                                     uint64_t slot0, uint32_t nb, uint32_t nbc, uint32_t bc) {
    const uint32_t tid = threadIdx.x;
    const uint32_t row = tid >> 2, col = (tid & 3u) * 8u;
    const uint64_t slot = slot0 + (row < nb ? row : 0u);
    const float scale = tid < nb ? xsc[(slot0 + tid) * nbc + bc] : 0.0f;
    // The launch accepts word-aligned inputs, not necessarily a uint4-aligned base.
    if (row < ((nb + 15u) & ~15u)) {
        __builtin_memcpy(&sm.s.a8[row][col], a8 + (slot * nbc + bc) * 32u + col, 32);
    }
    if (tid < TFQ6_WMMA_V2_BM) sm.s.xsc[tid] = scale;
}

// Decode 4 k-tiles per M-wave (2 M-waves x 8 N-waves) directly into LDS b_sm (eliminating pack_b shuffles).
template <int RATE_KIND>
__device__ __forceinline__ void tfq6_wmma_v2_decode_b4(const uint32_t* __restrict__ row_w, uint32_t bc,
                                                       const Tfq6LaneDesc& d, uint32_t mw, uint32_t nw, uint32_t lane,
                                                       uint32_t (&b_sm)[8][8][16][4]) {
    const uint32_t tw_n = (RATE_KIND == 1) ? 36u : d.tw();
    const uint64_t tw_step = (RATE_KIND == 1) ? 288ull : static_cast<uint64_t>(8u) * tw_n;
    const uint32_t* tile_p = row_w + static_cast<uint64_t>(bc) * (static_cast<uint64_t>(tw_n) << 6) +
                             static_cast<uint64_t>(nw) * tw_n + static_cast<uint64_t>(mw * 4u) * tw_step;
    uint32_t w0[4], w1[4];
    tfq6_load_tile4<RATE_KIND>(tile_p, tw_step, tw_n, lane, w0, w1);
    const uint32_t c_lo = lane >> 2, c_hi = c_lo + 8u, t = lane & 3u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t pk_lo, pk_hi;
        tfq6_decode_loaded_i8<RATE_KIND>(w0[j], w1[j], d, lane, pk_lo, pk_hi);
        b_sm[nw][mw * 4u + j][c_lo][t] = pk_lo;
        b_sm[nw][mw * 4u + j][c_hi][t] = pk_hi;
    }
}

__device__ __forceinline__ void tfq6_wmma_v2_dot_accum(const uint32_t (&b_sm)[8][8][16][4],
                                                       const uint32_t (*a8)[TFQ6_WMMA_A8_STRIDE], const float* xsc,
                                                       float fsc, uint32_t row_base, uint32_t nb, uint32_t nw,
                                                       uint32_t lane, float (&acc)[2][8]) {
    if (row_base >= nb) return;
    tfq6_i32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    tfq6_i32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t r_lane = lane & 15u;
    const bool has1 = (row_base + 16u) < nb;
    const uint32_t a_row0 = (TFQ6_WMMA_V2_PAD || row_base + r_lane < nb) ? (row_base + r_lane) : 0u;
    const uint32_t a_row1 = (TFQ6_WMMA_V2_PAD || row_base + 16u + r_lane < nb) ? row_base + 16u + r_lane : 0u;
#pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
#if defined(__GFX11__)
        const Tfq6WmmaFrag bf = *reinterpret_cast<const tfq6_i32x4*>(b_sm[nw][s][r_lane]);
#else
        const Tfq6WmmaFrag bf = *reinterpret_cast<const tfq6_i32x2*>(&b_sm[nw][s][r_lane][(lane >> 4) * 2u]);
#endif
        const uint32_t jcol = s * 4u;
        c0 = tfq6_wmma_i8(tfq6_wmma_load_a(a8, a_row0, jcol, lane), bf, c0);
        if (has1) c1 = tfq6_wmma_i8(tfq6_wmma_load_a(a8, a_row1, jcol, lane), bf, c1);
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t row0 = row_base + tfq6_wmma_c_row(lane, i);
        if (TFQ6_WMMA_V2_PAD || row0 < nb) acc[0][i] = fmaf(static_cast<float>(c0[i]), fsc * xsc[row0], acc[0][i]);
    }
    if (has1) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t row1 = row_base + 16u + tfq6_wmma_c_row(lane, i);
            if (TFQ6_WMMA_V2_PAD || row1 < nb) acc[1][i] = fmaf(static_cast<float>(c1[i]), fsc * xsc[row1], acc[1][i]);
        }
    }
}

// The output aliases A and B in LDS. Flush whole 32-row wave bands before reusing that storage.
__device__ __forceinline__ void tfq6_wmma_v2_flush(float (*out)[128], const float (&lo)[2][8],
                                                   const float (&hi)[2][8], uint32_t h_base, uint32_t row_base,
                                                   uint32_t out_col, uint32_t lane) {
    if ((h_base & 63u) != row_base) return;
#pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t r = tm * 16u + tfq6_wmma_c_row(lane, i);
            out[r][out_col] = h_base < 64u ? lo[tm][i] : hi[tm][i];
        }
    }
}

// Pre-quantize x into contiguous per-slot gate (and distinct up) A8 blocks once across all inter tiles.
__device__ __forceinline__ void tfq6_moe_prep_gu_a8_impl(
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, uint32_t* __restrict__ g_a8,
    float* __restrict__ g_xsc, uint32_t* __restrict__ u_a8, float* __restrict__ u_xsc, uint32_t dims, uint32_t experts,
    uint32_t x_div, uint32_t x_stride, uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || x_div == 0u || x_stride < dims) __builtin_trap();
    const uint32_t bc = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    if (first < 0) __builtin_trap();

    __shared__ Tfq6ExpertMeta s_em;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();

    const uint32_t nrows = static_cast<uint32_t>(nrows_i);
    const uint32_t in_f32 = flags & 1u, nbc = dims >> 7;
    const bool g_su = (s_em.flags & 1u) != 0u, u_su = (s_em.flags & 4u) != 0u;
    const bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    const uint32_t col = bc * 128u + lane * 4u;

    float4 sg = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 su = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (g_su) {
        if (!su_sv) __builtin_trap();
        const uint16_t* p = su_sv + s_em.gate_su_off + col;
        sg = make_float4(tfq6_half_to_f32(p[0]), tfq6_half_to_f32(p[1]), tfq6_half_to_f32(p[2]),
                         tfq6_half_to_f32(p[3]));
    }
    if (u_su && !same_su) {
        if (!su_sv) __builtin_trap();
        const uint16_t* p = su_sv + s_em.up_su_off + col;
        su = make_float4(tfq6_half_to_f32(p[0]), tfq6_half_to_f32(p[1]), tfq6_half_to_f32(p[2]),
                         tfq6_half_to_f32(p[3]));
    }

    for (uint32_t m = warp; m < nrows; m += 8u) {
        const uint64_t slot = static_cast<uint64_t>(first) + m;
        const uint32_t pair = static_cast<uint32_t>(members[slot]);
        const uint64_t src = static_cast<uint64_t>(pair / x_div) * x_stride;
        const float4 vx_raw = tfq6_load4_x(x, src, col, in_f32);
        {
            float4 vx = g_su ? make_float4(vx_raw.x * sg.x, vx_raw.y * sg.y, vx_raw.z * sg.z, vx_raw.w * sg.w) : vx_raw;
            tfq6_fwht128_simd4(vx, lane);
            uint32_t pk;
            float sc;
            tfq6_quant_a8_wave(vx, pk, sc);
            g_a8[slot * (dims >> 2) + bc * 32u + lane] = pk;
            if (lane == 0u) g_xsc[slot * nbc + bc] = sc;
        }
        if (!same_su) {
            float4 vx = u_su ? make_float4(vx_raw.x * su.x, vx_raw.y * su.y, vx_raw.z * su.z, vx_raw.w * su.w) : vx_raw;
            tfq6_fwht128_simd4(vx, lane);
            uint32_t pk;
            float sc;
            tfq6_quant_a8_wave(vx, pk, sc);
            u_a8[slot * (dims >> 2) + bc * 32u + lane] = pk;
            if (lane == 0u) u_xsc[slot * nbc + bc] = sc;
        }
    }
}

// 2x8 wave-tiled gate+up WMMA reading pre-quantized A8 inputs and emitting down A8 inputs directly in the epilogue.
__device__ __forceinline__ void tfq6_moe_gu_a8_wmma_fused_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const uint32_t* __restrict__ g_a8, const float* __restrict__ g_xsc,
    const uint32_t* __restrict__ u_a8, const float* __restrict__ u_xsc, const int32_t* __restrict__ items,
    uint32_t* __restrict__ dn_a8, float* __restrict__ dn_xsc, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t act_mode, float param0, float param1, uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u || act_mode > 2u ||
        (act_mode == 2u && (!(param0 > 0.0f) || !(param1 > 0.0f)))) {
        __builtin_trap();
    }
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0 || eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    if (first < 0) __builtin_trap();

    __shared__ Tfq6WmmaV2GuSm sm;
    __shared__ Tfq6ExpertMeta s_em;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t mw = warp >> 3, nw = warp & 7u;
    const uint32_t nrows = static_cast<uint32_t>(nrows_i);
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();
    if (s_em.gate_rate_x2 < 3u || s_em.gate_rate_x2 > 12u || s_em.up_rate_x2 < 3u || s_em.up_rate_x2 > 12u) {
        __builtin_trap();
    }

    const uint32_t nbc = dims >> 7, nbc_dn = inter >> 7, act_f32 = (flags >> 1) & 1u;
    const bool g_su = (s_em.flags & 1u) != 0u, g_sv = (s_em.flags & 2u) != 0u;
    const bool u_su = (s_em.flags & 4u) != 0u, u_sv = (s_em.flags & 8u) != 0u;
    const bool d_su = (s_em.flags & 16u) != 0u;
    const bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    const uint32_t out_col = nw * 16u + (lane & 15u);
    const uint32_t row_base = mw * 32u;

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_WMMA_V2_BM) {
        const uint32_t nb = (nrows - m0 < TFQ6_WMMA_V2_BM) ? (nrows - m0) : TFQ6_WMMA_V2_BM;
        const uint64_t slot0 = static_cast<uint64_t>(first) + m0;
        float g_acc[2][8], u_acc[2][8];
        float g_hi[2][8] = {}, u_hi[2][8] = {};
#pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm)
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                g_acc[tm][i] = 0.0f;
                u_acc[tm][i] = 0.0f;
            }

#pragma unroll 1
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t r2 = (p == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
            const Tfq6LaneDesc ld = tfq6_make_lane_desc(r2, lane);
            const uint32_t* rw = words + ((p == 0u) ? s_em.gate_word_off : s_em.up_word_off) +
                                 static_cast<uint64_t>(br) * nbc * (256ull * r2);
            const uint16_t* sc =
                scales + ((p == 0u) ? s_em.gate_sc_off : s_em.up_sc_off) + static_cast<uint64_t>(br) * nbc;
            const uint32_t* a8_src = (p == 0u || same_su) ? g_a8 : u_a8;
            const float* xsc_src = (p == 0u || same_su) ? g_xsc : u_xsc;
            if (p == 1u) __syncthreads();
            for (uint32_t bc = 0u; bc < nbc; ++bc) {
                float fsc;
                if constexpr (TFQ6_WMMA_V2_PAD) {
                    fsc = tfq6_half_to_f32(sc[bc]) * ld.unit;
                    tfq6_wmma_v2_stage_a(sm, a8_src, xsc_src, slot0, nb, nbc, bc);
                } else {
                    for (uint32_t m = warp; m < nb; m += 16u) {
                        const uint64_t slot = slot0 + m;
                        sm.s.a8[m][lane] = a8_src[slot * (dims >> 2) + bc * 32u + lane];
                        if (lane == 0u) sm.s.xsc[m] = xsc_src[slot * nbc + bc];
                    }
                }
                if (r2 == 9u) tfq6_wmma_v2_decode_b4<1>(rw, bc, ld, mw, nw, lane, sm.s.b_sm);
                else if (r2 <= 8u) tfq6_wmma_v2_decode_b4<0>(rw, bc, ld, mw, nw, lane, sm.s.b_sm);
                else tfq6_wmma_v2_decode_b4<2>(rw, bc, ld, mw, nw, lane, sm.s.b_sm);
                __syncthreads();

                if constexpr (!TFQ6_WMMA_V2_PAD) fsc = tfq6_half_to_f32(sc[bc]) * ld.unit;
                if (p == 0u) tfq6_wmma_v2_dot_accum(sm.s.b_sm, sm.s.a8, sm.s.xsc, fsc, row_base, nb, nw, lane, g_acc);
                else tfq6_wmma_v2_dot_accum(sm.s.b_sm, sm.s.a8, sm.s.xsc, fsc, row_base, nb, nw, lane, u_acc);
                if constexpr (TFQ6_WMMA_V2_PAD) {
                    if (p == 0u) {
                        tfq6_wmma_v2_dot_accum(sm.s.b_sm, sm.s.a8, sm.s.xsc, fsc, row_base + 64u, nb, nw, lane, g_hi);
                    } else {
                        tfq6_wmma_v2_dot_accum(sm.s.b_sm, sm.s.a8, sm.s.xsc, fsc, row_base + 64u, nb, nw, lane, u_hi);
                    }
                }
                if (bc + 1u < nbc) __syncthreads();
            }
        }

        const uint32_t col = br * 128u + lane * 4u;
        constexpr uint32_t step = TFQ6_WMMA_V2_ROWS;
        for (uint32_t h_base = 0u; h_base < nb; h_base += step) {
            const uint32_t h_rows = (nb - h_base < step) ? (nb - h_base) : step;
            __syncthreads();
            if constexpr (TFQ6_WMMA_V2_PAD) {
                tfq6_wmma_v2_flush(sm.y.g, g_acc, g_hi, h_base, row_base, out_col, lane);
                tfq6_wmma_v2_flush(sm.y.u, u_acc, u_hi, h_base, row_base, out_col, lane);
            } else if (h_base >= row_base && h_base < row_base + 32u) {
                const uint32_t tm = (h_base - row_base) >> 4;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t r_loc = tfq6_wmma_c_row(lane, i);
                    if (r_loc < h_rows) {
                        sm.y.g[r_loc][out_col] = (tm == 0u) ? g_acc[0][i] : g_acc[1][i];
                        sm.y.u[r_loc][out_col] = (tm == 0u) ? u_acc[0][i] : u_acc[1][i];
                    }
                }
            }
            __syncthreads();
            for (uint32_t row = warp; row < h_rows; row += 16u) {
                float4 vg = *reinterpret_cast<const float4*>(sm.y.g[row] + lane * 4u);
                float4 vu = *reinterpret_cast<const float4*>(sm.y.u[row] + lane * 4u);
                tfq6_fwht128_simd4(vg, lane);
                tfq6_fwht128_simd4(vu, lane);
                vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, g_sv);
                vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, u_sv);
                float4 va = tfq6_activate4(vg, vu, act_mode, param0, param1);
                if (act_f32) {
                    va = make_float4(tfq6_canonical_f32(va.x), tfq6_canonical_f32(va.y), tfq6_canonical_f32(va.z),
                                     tfq6_canonical_f32(va.w));
                } else {
                    va = make_float4(tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(va.x)),
                                     tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(va.y)),
                                     tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(va.z)),
                                     tfq6_bf16_to_f32(tfq6_f32_to_bf16_rn(va.w)));
                }
                va = tfq6_mul_su(va, su_sv, s_em.down_su_off, col, d_su);
                tfq6_fwht128_simd4(va, lane);
                uint32_t pk;
                float sc;
                tfq6_quant_a8_wave(va, pk, sc);
                const uint64_t slot = slot0 + h_base + row;
                dn_a8[slot * (inter >> 2) + br * 32u + lane] = pk;
                if (lane == 0u) dn_xsc[slot * nbc_dn + br] = sc;
                // Keep the single-panel epilogue straight-line on other chips.
                if constexpr (!TFQ6_WMMA_V2_PAD) break;
            }
        }
        if (m0 + TFQ6_WMMA_V2_BM < nrows) __syncthreads();
    }
}

// 2x8 wave-tiled down-projection WMMA reading contiguous pre-quantized A8 activations from gu_a8_wmma_fused.
__device__ __forceinline__ void tfq6_moe_down_a8_wmma_fused_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const Tfq6ExpertMeta* __restrict__ metas, const uint32_t* __restrict__ dn_a8, const float* __restrict__ dn_xsc,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    if (dims == 0u || (dims & 127u) != 0u || inter == 0u || (inter & 127u) != 0u) __builtin_trap();
    const uint32_t br = blockIdx.x;
    const uint64_t item3 = static_cast<uint64_t>(blockIdx.y) * 3ull;
    const int32_t eid = items[item3], first = items[item3 + 1ull], nrows_i = items[item3 + 2ull];
    if (nrows_i <= 0) return;
    if (first < 0) __builtin_trap();

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t out_f32 = (flags >> 1) & 1u, nrows = static_cast<uint32_t>(nrows_i);
    const uint64_t first64 = static_cast<uint64_t>(first);
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        const uint32_t col = br * 128u + lane * 4u;
        for (uint32_t m = warp; m < nrows; m += 16u) {
            const uint32_t pair = static_cast<uint32_t>(members[first64 + m]);
            tfq6_store4_y(y_out, static_cast<uint64_t>(pair) * dims, col, make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                          out_f32);
        }
        return;
    }

    __shared__ Tfq6WmmaV2DownSm sm;
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ uint32_t s_pair[TFQ6_WMMA_V2_BM];
    if (tid == 0u) s_em = metas[eid];
    if (tid < (nrows < TFQ6_WMMA_V2_BM ? nrows : TFQ6_WMMA_V2_BM)) {
        s_pair[tid] = static_cast<uint32_t>(members[first64 + tid]);
    }
    __syncthreads();
    if (s_em.down_rate_x2 < 3u || s_em.down_rate_x2 > 12u) __builtin_trap();

    const uint32_t mw = warp >> 3, nw = warp & 7u, nbc = inter >> 7;
    const bool d_sv = (s_em.flags & 32u) != 0u;
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint32_t out_col = nw * 16u + (lane & 15u);
    const uint32_t row_base = mw * 32u;
#if !defined(__gfx1151__)
    const Tfq6LaneDesc dd = tfq6_make_lane_desc(s_em.down_rate_x2, lane);
#endif

    for (uint32_t m0 = 0u; m0 < nrows; m0 += TFQ6_WMMA_V2_BM) {
        const uint32_t nb = (nrows - m0 < TFQ6_WMMA_V2_BM) ? (nrows - m0) : TFQ6_WMMA_V2_BM;
        const uint64_t slot0 = first64 + m0;
        if (m0 > 0u) {
            if (tid < nb) s_pair[tid] = static_cast<uint32_t>(members[slot0 + tid]);
            __syncthreads();
        }
        float acc[2][8];
        float acc_hi[2][8] = {};
#pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm)
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) acc[tm][i] = 0.0f;

        for (uint32_t bc = 0u; bc < nbc; ++bc) {
#if defined(__gfx1151__)
            // Limit the descriptor lifetime with two accumulator panels and the 12-wave register budget.
            const Tfq6LaneDesc dd = tfq6_make_lane_desc(s_em.down_rate_x2, lane);
#endif
            float fsc;
            if constexpr (TFQ6_WMMA_V2_PAD) {
                fsc = tfq6_half_to_f32(d_sc[bc]) * dd.unit;
                tfq6_wmma_v2_stage_a(sm, dn_a8, dn_xsc, slot0, nb, nbc, bc);
            } else {
                for (uint32_t m = warp; m < nb; m += 16u) {
                    const uint64_t slot = slot0 + m;
                    sm.s.a8[m][lane] = dn_a8[slot * (inter >> 2) + bc * 32u + lane];
                    if (lane == 0u) sm.s.xsc[m] = dn_xsc[slot * nbc + bc];
                }
            }
            if (s_em.down_rate_x2 == 9u) tfq6_wmma_v2_decode_b4<1>(d_rw, bc, dd, mw, nw, lane, sm.s.b_sm);
            else if (s_em.down_rate_x2 <= 8u) tfq6_wmma_v2_decode_b4<0>(d_rw, bc, dd, mw, nw, lane, sm.s.b_sm);
            else tfq6_wmma_v2_decode_b4<2>(d_rw, bc, dd, mw, nw, lane, sm.s.b_sm);
            __syncthreads();

            if constexpr (!TFQ6_WMMA_V2_PAD) fsc = tfq6_half_to_f32(d_sc[bc]) * dd.unit;
            tfq6_wmma_v2_dot_accum(sm.s.b_sm, sm.s.a8, sm.s.xsc, fsc, row_base, nb, nw, lane, acc);
            if constexpr (TFQ6_WMMA_V2_PAD) {
                tfq6_wmma_v2_dot_accum(sm.s.b_sm, sm.s.a8, sm.s.xsc, fsc, row_base + 64u, nb, nw, lane, acc_hi);
            }
            if (bc + 1u < nbc) __syncthreads();
        }

        const uint32_t col = br * 128u + lane * 4u;
        constexpr uint32_t step = TFQ6_WMMA_V2_ROWS;
        for (uint32_t h_base = 0u; h_base < nb; h_base += step) {
            const uint32_t h_rows = (nb - h_base < step) ? (nb - h_base) : step;
            __syncthreads();
            if constexpr (TFQ6_WMMA_V2_PAD) {
                tfq6_wmma_v2_flush(sm.y, acc, acc_hi, h_base, row_base, out_col, lane);
            } else if (h_base >= row_base && h_base < row_base + 32u) {
                const uint32_t tm = (h_base - row_base) >> 4;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t r_loc = tfq6_wmma_c_row(lane, i);
                    if (r_loc < h_rows) sm.y[r_loc][out_col] = (tm == 0u) ? acc[0][i] : acc[1][i];
                }
            }
            __syncthreads();
            for (uint32_t row = warp; row < h_rows; row += 16u) {
                float4 vy = *reinterpret_cast<const float4*>(sm.y[row] + lane * 4u);
                tfq6_fwht128_simd4(vy, lane);
                vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, d_sv);
                tfq6_store4_y(y_out, static_cast<uint64_t>(s_pair[h_base + row]) * dims, col, vy, out_f32);
                if constexpr (!TFQ6_WMMA_V2_PAD) break;
            }
        }
        if (m0 + TFQ6_WMMA_V2_BM < nrows) __syncthreads();
    }
}

#endif  // defined(__GFX11__) || defined(__GFX12__)

}  // namespace rocm
}  // namespace tf
