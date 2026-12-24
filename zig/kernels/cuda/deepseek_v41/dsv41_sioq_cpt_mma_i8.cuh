// 8 warps = 4-way M split (16 rows/warp -> BM=64) x 2 super-groups (32 cols/warp -> BN=64). 2-phase design: Phase 1:

namespace sioq_cpt {

// Dequantize 32 consecutive weights (8 groups starting at G0 = warp_m * 8) into 4 swizzled uint4s in sh_w.
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k32_quarter_fast(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4 (&dst_row)[4],
    uint32_t lane)
{
    // Load only the words actually referenced by groups [G0 .. G0+7]; nvcc dead-code-eliminates all unused words!
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t swz_row = (lane >> 1u) & 3u;

#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        uint32_t p[4];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            uint32_t base_eb = (G0 + ch * 2u + g2) * STEP4;
            uint16_t h[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                base_eb += P[j];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u;
                const uint32_t bo = bp & 31u;
                const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
                h[j] = sh_lut12_bf16[val & 0x0FFFu];
            }
            p[g2 * 2u + 0u] = (uint32_t)h[0] | ((uint32_t)h[1] << 16u);
            p[g2 * 2u + 1u] = (uint32_t)h[2] | ((uint32_t)h[3] << 16u);
        }
        dst_row[ch ^ swz_row] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_k32_dispatch_q(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4 (&sh_w)[4][2][32][4],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    if (warp_m == 0u) {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3,  0u>(sg_ptr, sh_lut12_bf16, sh_w[0][r_sg][lane], lane);
    } else if (warp_m == 1u) {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3,  8u>(sg_ptr, sh_lut12_bf16, sh_w[1][r_sg][lane], lane);
    } else if (warp_m == 2u) {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3, 16u>(sg_ptr, sh_lut12_bf16, sh_w[2][r_sg][lane], lane);
    } else {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3, 24u>(sg_ptr, sh_lut12_bf16, sh_w[3][r_sg][lane], lane);
    }
}

// Generic zero-stack-frame quarter dequant (state_bits=16, POP25, or non-standard rate_q4). Marked __noinline__ with
__device__ __noinline__ void dequant_k32_generic(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4* __restrict__ dst_row,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t warp_m,
    uint32_t lane)
{
    uint32_t p0, p1, p2, p3;
    rate_pat(nw, p0, p1, p2, p3);
    const uint32_t step4 = p0 + p1 + p2 + p3;
    const uint32_t total_bits = nw * 32u;
    const uint32_t s_mask = (1u << s_bits) - 1u;
    const uint32_t shift_up = 16u - s_bits;
    const bool use_lut12 = ((cb == 1u || cb == 2u) && s_bits == 12u);
    const uint32_t ps[4] = { p0, p1, p2, p3 };

    uint32_t end_bit = warp_m * 8u * step4;
    uint32_t cur_wi = (total_bits - (end_bit + p0)) >> 5u;
    uint32_t w_lo = load_sg_word(sg_ptr, nw, lane, cur_wi);
    uint32_t w_hi = load_sg_word(sg_ptr, nw, lane, (cur_wi + 1u < nw) ? (cur_wi + 1u) : 0u);
    const uint32_t swz_row = (lane >> 1u) & 3u;

    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        uint32_t p[4];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            uint16_t h[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                end_bit += ps[j];
                const uint32_t bp = total_bits - end_bit;
                const uint32_t wi = bp >> 5u;
                const uint32_t bo = bp & 31u;
                if (wi != cur_wi) {
                    w_hi = w_lo;
                    cur_wi = wi;
                    w_lo = load_sg_word(sg_ptr, nw, lane, wi);
                }
                const uint32_t val = (bo + s_bits > 32u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
                if (use_lut12) {
                    h[j] = sh_lut12_bf16[val & 0x0FFFu];
                } else {
                    const uint16_t st16 = (uint16_t)((val & s_mask) << shift_up);
                    h[j] = (cb == 2u) ? cpt_fp8_to_bf16_bits(eval_cpt_fp8(st16))
                                      : i8_to_bf16_bits((cb == 1u) ? eval_cpt_i8(st16) : eval_pop25_i8(st16));
                }
            }
            p[g2 * 2u + 0u] = (uint32_t)h[0] | ((uint32_t)h[1] << 16u);
            p[g2 * 2u + 1u] = (uint32_t)h[2] | ((uint32_t)h[3] << 16u);
        }
        dst_row[ch ^ swz_row] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

// Phase 1: dequant full 64x128 weight tile into sh_w[4][2][32][4] (4 warps per super-group in parallel).
__device__ __forceinline__ void dequant_tile_to_shw(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4 (&sh_w)[4][2][32][4],
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    if ((cb == 1u || cb == 2u) && s_bits == 12u) {
        switch (nw) {
            case  4u: dequant_k32_dispatch_q< 4u, 1u, 1u, 1u, 1u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  5u: dequant_k32_dispatch_q< 5u, 1u, 1u, 1u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  6u: dequant_k32_dispatch_q< 6u, 1u, 2u, 1u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  7u: dequant_k32_dispatch_q< 7u, 1u, 2u, 2u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  8u: dequant_k32_dispatch_q< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  9u: dequant_k32_dispatch_q< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 10u: dequant_k32_dispatch_q<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 11u: dequant_k32_dispatch_q<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 12u: dequant_k32_dispatch_q<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 13u: dequant_k32_dispatch_q<13u, 3u, 3u, 3u, 4u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 14u: dequant_k32_dispatch_q<14u, 3u, 4u, 3u, 4u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 16u: dequant_k32_dispatch_q<16u, 4u, 4u, 4u, 4u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            default: break;
        }
    }
    dequant_k32_generic(sg_ptr, sh_lut12_bf16, sh_w[warp_m][r_sg][lane], nw, s_bits, cb, warp_m, lane);
}

// Phase 2: 32 back-to-back BF16 mma.m16n8k16 over full K=128 (8 k16 steps x 4 n8 tiles), then fold * sc!
__device__ __forceinline__ void mma_full_k128_and_scale(
    const uint4 (&sh_x)[64][16],
    const uint4 (&sh_w)[4][2][32][4],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane,
    uint32_t rn,
    float sc,
    float (&acc)[4][4])
{
    const uint32_t m0 = warp_m * 16u;
    if (m0 >= rn) return;

    float tile_acc[4][4];
    const uint32_t w_swz_row = (lane >> 1u) & 3u;
    const uint32_t x_row = m0 + (lane & 15u);
    const uint32_t x_lane_hi = lane >> 4u;
    const uint32_t x_row_mask = lane & 7u;

#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ch0 = (s * 2u + 0u) ^ w_swz_row;
            const uint32_t ch1 = (s * 2u + 1u) ^ w_swz_row;
            uint32_t b_lo[4], b_hi[4], a0[4];
            qmm_frag::ldmatrix4(b_lo, &sh_w[q][r_sg][lane][ch0]);
            qmm_frag::ldmatrix4(b_hi, &sh_w[q][r_sg][lane][ch1]);
            const uint32_t k_chunk = q * 4u + s * 2u + x_lane_hi;
            qmm_frag::ldmatrix4(a0, &sh_x[x_row][k_chunk ^ x_row_mask]);

#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                if (q == 0u && s == 0u) {
                    qmm_frag::mma0(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                } else {
                    qmm_frag::mma(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            acc[ni][c] = fmaf(tile_acc[ni][c], sc, acc[ni][c]);
        }
    }
}

__device__ __forceinline__ uint16_t ld_u16_evict_first(const uint16_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t pol = tf_common::l2_evict_first_policy();
    uint16_t v;
    asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;\n" : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint8_t ld_u8_evict_first(const uint8_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t pol = tf_common::l2_evict_first_policy();
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n" : "=r"(v) : "l"(ptr), "l"(pol));
    return (uint8_t)v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_u64_evict_last(const uint2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t pol = tf_common::l2_evict_last_policy();
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float sioq_trellis_scale(
    const __half* __restrict__ s_base,
    uint32_t out_r,
    uint32_t rows,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode)
{
    if (scale_mode == 17u) {
        const float sup = __half2float(__ldg(s_base + out_r));
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = __ldg(u4_base + (uint64_t)out_r * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? ((uint32_t)(b >> 4u) & 0xFu) : ((uint32_t)b & 0xFu);
        return sup * ((float)(q + 1u) * (1.0f / 16.0f));
    }
    if (scale_mode == 16u) {
        return __half2float(__ldg(s_base + (uint64_t)out_r * tc_cnt + tc));
    }
    return __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc));
}

__device__ __forceinline__ float sioq_trellis_scale_dec(
    const __half* __restrict__ s_base,
    uint32_t out_r,
    uint32_t rows,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode)
{
    if (scale_mode == 17u) {
        const uint16_t sup_bits = ld_u16_evict_first(reinterpret_cast<const uint16_t*>(s_base + out_r));
        const float sup = __half2float(*reinterpret_cast<const __half*>(&sup_bits));
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = ld_u8_evict_first(u4_base + (uint64_t)out_r * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? ((uint32_t)(b >> 4u) & 0xFu) : ((uint32_t)b & 0xFu);
        return sup * ((float)(q + 1u) * (1.0f / 16.0f));
    }
    if (scale_mode == 16u) {
        const uint16_t s_bits = ld_u16_evict_first(reinterpret_cast<const uint16_t*>(s_base + (uint64_t)out_r * tc_cnt + tc));
        return __half2float(*reinterpret_cast<const __half*>(&s_bits));
    }
    const uint16_t s_bits = ld_u16_evict_first(reinterpret_cast<const uint16_t*>(s_base + (uint64_t)tr * tc_cnt + tc));
    return __half2float(*reinterpret_cast<const __half*>(&s_bits));
}

__device__ __forceinline__ void resolve_expert_ptrs(
    const uint32_t* w_base,
    const __half* s_base,
    uint64_t per_expert_data,
    uint32_t per_expert_scale,
    uint32_t default_rate_q4,
    const CptExpertMeta* meta,
    uint32_t slot,
    const uint32_t*& w_e,
    const __half*& s_e,
    uint32_t& nw)
{
    if (meta != nullptr) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(meta + slot));
        const uint64_t data_off = (uint64_t)raw.x | ((uint64_t)raw.y << 32u);
        if (data_off == CPT_EXPERT_ELIDED_OFF) __trap();
        const uint32_t scale_off = raw.z;
        w_e = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(w_base) + data_off);
        s_e = reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(s_base) + (uint64_t)scale_off);
        nw = raw.w & 0xFFFFu;
    } else {
        w_e = w_base + ((uint64_t)slot * per_expert_data) / 4ull;
        s_e = s_base + ((uint64_t)slot * (uint64_t)per_expert_scale) / 2ull;
        nw = default_rate_q4;
    }
}

__device__ __forceinline__ void mma_full_k128_and_scale_row(
    const uint4 (&sh_x)[64][16],
    const uint4 (&sh_w)[4][2][32][4],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane,
    uint32_t rn,
    const __half* __restrict__ s_base,
    uint32_t rows,
    uint32_t sg_row,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode,
    float scale_mult,
    float (&acc)[4][4])
{
    if (scale_mode != 16u && scale_mode != 17u && scale_mode != 18u) {
        float sc = __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc));
        if (scale_mult != 1.0f) sc *= scale_mult;
        mma_full_k128_and_scale(sh_x, sh_w, warp_m, r_sg, lane, rn, sc, acc);
        return;
    }
    const uint32_t m0 = warp_m * 16u;
    if (m0 >= rn) return;

    float tile_acc[4][4];
    const uint32_t w_swz_row = (lane >> 1u) & 3u;
    const uint32_t x_row = m0 + (lane & 15u);
    const uint32_t x_lane_hi = lane >> 4u;
    const uint32_t x_row_mask = lane & 7u;

#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ch0 = (s * 2u + 0u) ^ w_swz_row;
            const uint32_t ch1 = (s * 2u + 1u) ^ w_swz_row;
            uint32_t b_lo[4], b_hi[4], a0[4];
            qmm_frag::ldmatrix4(b_lo, &sh_w[q][r_sg][lane][ch0]);
            qmm_frag::ldmatrix4(b_hi, &sh_w[q][r_sg][lane][ch1]);
            const uint32_t k_chunk = q * 4u + s * 2u + x_lane_hi;
            qmm_frag::ldmatrix4(a0, &sh_x[x_row][k_chunk ^ x_row_mask]);

#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                if (q == 0u && s == 0u) {
                    qmm_frag::mma0(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                } else {
                    qmm_frag::mma(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                }
            }
        }
    }

    const uint32_t col_base = sg_row * 32u + (lane & 3u) * 2u;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        float sc0 = sioq_trellis_scale(s_base, col_base + ni * 8u + 0u, rows, tr, tc, tc_cnt, scale_mode);
        float sc1 = sioq_trellis_scale(s_base, col_base + ni * 8u + 1u, rows, tr, tc, tc_cnt, scale_mode);
        if (scale_mult != 1.0f) {
            sc0 *= scale_mult;
            sc1 *= scale_mult;
        }
        acc[ni][0] = fmaf(tile_acc[ni][0], sc0, acc[ni][0]);
        acc[ni][1] = fmaf(tile_acc[ni][1], sc1, acc[ni][1]);
        acc[ni][2] = fmaf(tile_acc[ni][2], sc0, acc[ni][2]);
        acc[ni][3] = fmaf(tile_acc[ni][3], sc1, acc[ni][3]);
    }
}

}  // namespace sioq_cpt

// BLACKWELL SM_121A FULL-RATE FP8 TENSOR CORE PATH FOR CPT-FP8 (cb == 2)
