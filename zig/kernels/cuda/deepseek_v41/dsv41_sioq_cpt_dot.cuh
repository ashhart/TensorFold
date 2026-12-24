// =========================================================================

namespace sioq_cpt {

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_ring128_dot_fast_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (* __restrict__ sh_x)[128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        uint32_t base_eb = g * STEP4;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            const float wv = (float)sh_lut12[val & 0x0FFFu];
            const uint32_t idx = g * 4u + j;
            o0 = fmaf(wv, sh_x[0][idx], o0);
            if constexpr (RN >= 2u) o1 = fmaf(wv, sh_x[1][idx], o1);
            if constexpr (RN >= 4u) {
                o2 = fmaf(wv, sh_x[2][idx], o2);
                o3 = fmaf(wv, sh_x[3][idx], o3);
            }
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_fp8_ring128_dot_fast_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (* __restrict__ sh_x)[128],
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        uint32_t base_eb = g * STEP4;
        uint8_t eb[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            eb[j] = sh_lut12_fp8[val & 0x0FFFu];
        }
        float wv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const __nv_fp8x2_storage_t p01 = (uint16_t)eb[0] | ((uint16_t)eb[1] << 8u);
        const __nv_fp8x2_storage_t p23 = (uint16_t)eb[2] | ((uint16_t)eb[3] << 8u);
        const __half2 h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(p01, __NV_E4M3));
        const __half2 h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(p23, __NV_E4M3));
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        wv[0] = f01.x; wv[1] = f01.y; wv[2] = f23.x; wv[3] = f23.y;
#else
        wv[0] = cpt_fp8_to_f32(eb[0]);
        wv[1] = cpt_fp8_to_f32(eb[1]);
        wv[2] = cpt_fp8_to_f32(eb[2]);
        wv[3] = cpt_fp8_to_f32(eb[3]);
#endif
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t idx = g * 4u + j;
            o0 = fmaf(wv[j], sh_x[0][idx], o0);
            if constexpr (RN >= 2u) o1 = fmaf(wv[j], sh_x[1][idx], o1);
            if constexpr (RN >= 4u) {
                o2 = fmaf(wv[j], sh_x[2][idx], o2);
                o3 = fmaf(wv[j], sh_x[3][idx], o3);
            }
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t RN>
__device__ __noinline__ float4 trellis_ring128_dot_generic_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (* __restrict__ sh_x)[128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t lane)
{
    uint32_t p0, p1, p2, p3;
    rate_pat(nw, p0, p1, p2, p3);
    const uint32_t total_bits = nw * 32u;
    const uint32_t s_mask = (1u << s_bits) - 1u;
    const uint32_t shift_up = 16u - s_bits;
    const bool use_lut12_i8 = (cb == 1u && s_bits == 12u);
    const bool use_lut12_fp8 = (cb == 2u && s_bits == 12u);

    uint32_t cur_wi = nw - 1u;
    uint32_t w_hi = load_sg_word(sg_ptr, nw, lane, 0u);
    uint32_t w_lo = load_sg_word(sg_ptr, nw, lane, cur_wi);
    uint32_t end_bit = 0u;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t ps[4] = { p0, p1, p2, p3 };
    for (uint32_t t = 0u; t < 128u; t += 4u) {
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
            float wv;
            if (use_lut12_i8) {
                wv = (float)sh_lut12[val & 0x0FFFu];
            } else if (use_lut12_fp8) {
                wv = cpt_fp8_to_f32(reinterpret_cast<const uint8_t*>(sh_lut12)[val & 0x0FFFu]);
            } else {
                const uint16_t st16 = (uint16_t)((val & s_mask) << shift_up);
                wv = (cb == 2u) ? cpt_fp8_to_f32(eval_cpt_fp8(st16))
                                : (float)((cb == 1u) ? eval_cpt_i8(st16) : eval_pop25_i8(st16));
            }
            o0 = fmaf(wv, sh_x[0][t + j], o0);
            if constexpr (RN >= 2u) o1 = fmaf(wv, sh_x[1][t + j], o1);
            if constexpr (RN >= 4u) {
                o2 = fmaf(wv, sh_x[2][t + j], o2);
                o3 = fmaf(wv, sh_x[3][t + j], o3);
            }
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t RN, uint32_t XROWS>
__device__ __forceinline__ float4 trellis_ring128_dot_tile_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (&sh_x)[XROWS][128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t lane)
{
    static_assert(XROWS >= RN, "sh_x rows must cover RN");
    const float (* __restrict__ sh_x_ptr)[128] = &sh_x[0];
    if (cb == 1u && s_bits == 12u) {
        switch (nw) {
            case  4u: return cpt12_ring128_dot_fast_rn< 4u, 1u, 1u, 1u, 1u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  5u: return cpt12_ring128_dot_fast_rn< 5u, 1u, 1u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  6u: return cpt12_ring128_dot_fast_rn< 6u, 1u, 2u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  7u: return cpt12_ring128_dot_fast_rn< 7u, 1u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  8u: return cpt12_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  9u: return cpt12_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 10u: return cpt12_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 11u: return cpt12_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 12u: return cpt12_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 13u: return cpt12_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 14u: return cpt12_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 16u: return cpt12_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            default: break;
        }
    } else if (cb == 2u && s_bits == 12u) {
        const uint8_t* lut_fp8 = reinterpret_cast<const uint8_t*>(sh_lut12);
        switch (nw) {
            case  4u: return cpt12_fp8_ring128_dot_fast_rn< 4u, 1u, 1u, 1u, 1u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  5u: return cpt12_fp8_ring128_dot_fast_rn< 5u, 1u, 1u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  6u: return cpt12_fp8_ring128_dot_fast_rn< 6u, 1u, 2u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  7u: return cpt12_fp8_ring128_dot_fast_rn< 7u, 1u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  8u: return cpt12_fp8_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  9u: return cpt12_fp8_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 10u: return cpt12_fp8_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 11u: return cpt12_fp8_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 12u: return cpt12_fp8_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 13u: return cpt12_fp8_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 14u: return cpt12_fp8_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 16u: return cpt12_fp8_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            default: break;
        }
    }
    return trellis_ring128_dot_generic_rn<RN>(sg_ptr, sh_x_ptr, sh_lut12, nw, s_bits, cb, lane);
}

}  // namespace sioq_cpt

// PREFILL / BATCHED TENSOR CORE MMA (sm_121a BF16 mma.m16n8k16 -> FP32)
