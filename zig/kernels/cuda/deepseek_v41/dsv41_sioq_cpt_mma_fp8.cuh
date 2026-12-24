// Uses mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 (2x BF16 Tensor Core peak, 4 KiB E4M3 LUT, 9
namespace sioq_cpt {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k32_quarter_fp8_fast(
    const uint32_t* __restrict__ sg_ptr,
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint8_t* __restrict__ dst_k32,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_k32);

#pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t base_eb = (G0 + g) * STEP4;
        uint32_t pack4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            pack4 |= (uint32_t)sh_lut12_fp8[val & 0x0FFFu] << (j * 8u);
        }
        dst_u32[g] = pack4;
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_k32_fp8_dispatch_q(
    const uint32_t* __restrict__ sg_ptr,
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint8_t (&sh_w_fp8)[2][32][144],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    uint8_t* dst = &sh_w_fp8[r_sg][lane][warp_m * 32u];
    if (warp_m == 0u)      dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3,  0u>(sg_ptr, sh_lut12_fp8, dst, lane);
    else if (warp_m == 1u) dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3,  8u>(sg_ptr, sh_lut12_fp8, dst, lane);
    else if (warp_m == 2u) dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3, 16u>(sg_ptr, sh_lut12_fp8, dst, lane);
    else                   dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3, 24u>(sg_ptr, sh_lut12_fp8, dst, lane);
}

__device__ __forceinline__ void dequant_tile_to_shw_fp8(
    const uint32_t* __restrict__ sg_ptr,
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint8_t (&sh_w_fp8)[2][32][144],
    uint32_t nw,
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    switch (nw) {
        case  4u: dequant_k32_fp8_dispatch_q< 4u, 1u, 1u, 1u, 1u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  5u: dequant_k32_fp8_dispatch_q< 5u, 1u, 1u, 1u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  6u: dequant_k32_fp8_dispatch_q< 6u, 1u, 2u, 1u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  7u: dequant_k32_fp8_dispatch_q< 7u, 1u, 2u, 2u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  8u: dequant_k32_fp8_dispatch_q< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  9u: dequant_k32_fp8_dispatch_q< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 10u: dequant_k32_fp8_dispatch_q<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 11u: dequant_k32_fp8_dispatch_q<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 12u: dequant_k32_fp8_dispatch_q<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 13u: dequant_k32_fp8_dispatch_q<13u, 3u, 3u, 3u, 4u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 14u: dequant_k32_fp8_dispatch_q<14u, 3u, 4u, 3u, 4u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 16u: dequant_k32_fp8_dispatch_q<16u, 4u, 4u, 4u, 4u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        default: __trap();
    }
}

__device__ __forceinline__ void warp_quant_bf16_128_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_row144,
    float* __restrict__ dst_xsc,
    uint32_t lane)
{
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + lane * 4u));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (uint32_t d = 16u; d >= 1u; d >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float xsc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    if (lane == 0u) *dst_xsc = xsc;
    const float inv = 1.0f / xsc;
    const uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(dst_row144 + lane * 4u) = (uint32_t)p0 | ((uint32_t)p1 << 16u);
}

__device__ __forceinline__ void mma_full_k128_fp8_and_scale_row(
    const uint8_t (&sh_x_fp8)[64][144],
    const float (&sh_xsc)[64],
    const uint8_t (&sh_w_fp8)[2][32][144],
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
    const uint32_t m0 = warp_m * 16u;
    if (m0 >= rn) return;

    float tile_acc[4][4];
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) tile_acc[ni][c] = 0.0f;

    const uint32_t g = lane >> 2u;   // 0..7
    const uint32_t t = lane & 3u;    // 0..3

#pragma unroll
    for (uint32_t tk = 0u; tk < 4u; ++tk) {
        const uint8_t* a0p = &sh_x_fp8[m0 + g][tk * 32u + t * 4u];
        const uint8_t* a1p = &sh_x_fp8[m0 + g + 8u][tk * 32u + t * 4u];
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(a0p),
            *reinterpret_cast<const uint32_t*>(a1p),
            *reinterpret_cast<const uint32_t*>(a0p + 16u),
            *reinterpret_cast<const uint32_t*>(a1p + 16u),
        };
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint8_t* bp = &sh_w_fp8[r_sg][ni * 8u + g][tk * 32u + t * 4u];
            const uint32_t b[2] = {
                *reinterpret_cast<const uint32_t*>(bp),
                *reinterpret_cast<const uint32_t*>(bp + 16u),
            };
            tf_tfq5_mma::mma_e4m3_v(tile_acc[ni], a, b);
        }
    }

    const float xsc_lo = sh_xsc[m0 + g];
    const float xsc_hi = sh_xsc[m0 + g + 8u];
    if (scale_mode == 17u || scale_mode == 16u) {
        const uint32_t col_base = sg_row * 32u + t * 2u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            float sc0 = sioq_trellis_scale(s_base, col_base + ni * 8u + 0u, rows, tr, tc, tc_cnt, scale_mode);
            float sc1 = sioq_trellis_scale(s_base, col_base + ni * 8u + 1u, rows, tr, tc, tc_cnt, scale_mode);
            if (scale_mult != 1.0f) {
                sc0 *= scale_mult;
                sc1 *= scale_mult;
            }
            acc[ni][0] = fmaf(tile_acc[ni][0], sc0 * xsc_lo, acc[ni][0]);
            acc[ni][1] = fmaf(tile_acc[ni][1], sc1 * xsc_lo, acc[ni][1]);
            acc[ni][2] = fmaf(tile_acc[ni][2], sc0 * xsc_hi, acc[ni][2]);
            acc[ni][3] = fmaf(tile_acc[ni][3], sc1 * xsc_hi, acc[ni][3]);
        }
    } else {
        float sc = __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc));
        if (scale_mult != 1.0f) sc *= scale_mult;
        const float slo = sc * xsc_lo;
        const float shi = sc * xsc_hi;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            acc[ni][0] = fmaf(tile_acc[ni][0], slo, acc[ni][0]);
            acc[ni][1] = fmaf(tile_acc[ni][1], slo, acc[ni][1]);
            acc[ni][2] = fmaf(tile_acc[ni][2], shi, acc[ni][2]);
            acc[ni][3] = fmaf(tile_acc[ni][3], shi, acc[ni][3]);
        }
    }
}
#endif

// Helper: load 128 BF16 elements (4 BF16s per lane as uint2) into float[128] within a single warp.
__device__ __forceinline__ void warp_load_bf16_128(
    const __nv_bfloat16* __restrict__ src,
    float (&dst)[128],
    uint32_t lane)
{
    const uint2 v = ld_u64_evict_last(reinterpret_cast<const uint2*>(src + lane * 4u));
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const float2 flo = __bfloat1622float2(lo);
    const float2 fhi = __bfloat1622float2(hi);
    dst[lane * 4u + 0u] = flo.x;
    dst[lane * 4u + 1u] = flo.y;
    dst[lane * 4u + 2u] = fhi.x;
    dst[lane * 4u + 3u] = fhi.y;
}

// Bit-exact 0-ULP warp-wide actq32 for 32 lanes holding 1 SwiGLU float each (sg_row*32 .. sg_row*32+31). Matches
__device__ __forceinline__ void warp_actq32_store(
    float v,
    uint8_t* __restrict__ codes_row,
    uint8_t* __restrict__ scales_row,
    uint32_t sg_row,
    uint32_t lane)
{
    int bad = isfinite(v) ? 0 : 1;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        bad |= __shfl_xor_sync(0xffffffffu, bad, o);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if (bad) {
        codes_row[sg_row * 32u + lane] = 0x7fu;
        if (lane == 0u) scales_row[sg_row] = 0xffu;
        return;
    }
    const int e = rel::fp8_exponent(amax);
    const uint32_t c = rel::e4m3_code(fminf(fabsf(v) * rel::pow2(-e), 448.0f));
    codes_row[sg_row * 32u + lane] = (uint8_t)(c | (signbit(v) ? 0x80u : 0u));
    if (lane == 0u) scales_row[sg_row] = (uint8_t)(e + 127);
}

// Bit-exact 0-ULP quad actq32 epilogue for MMA warps (4 lanes per row holding 8 floats = exact 32-channel group).
__device__ __forceinline__ void mma_quad_actq32_store(
    const float (&acc_g)[4][4],
    const float (&acc_u)[4][4],
    int h,
    bool valid,
    uint32_t pair_idx,
    float wt,
    float limit,
    uint8_t* __restrict__ hq_codes,
    uint8_t* __restrict__ hq_scales,
    uint32_t inter,
    uint32_t sg_row,
    uint32_t t_lane)
{
    float v[8];
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        v[2u * ni + 0u] = valid ? ds_swiglu_weighted(acc_g[ni][2 * h + 0], acc_u[ni][2 * h + 0], limit, wt) : 0.0f;
        v[2u * ni + 1u] = valid ? ds_swiglu_weighted(acc_g[ni][2 * h + 1], acc_u[ni][2 * h + 1], limit, wt) : 0.0f;
    }
    uint8_t code[8];
    uint32_t scale;
    rel::actq_quad(v, code, scale);
    if (!valid) return;
    uint8_t* cdst = hq_codes + (uint64_t)pair_idx * inter + sg_row * 32u;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        cdst[ni * 8u + t_lane * 2u + 0u] = code[2u * ni + 0u];
        cdst[ni * 8u + t_lane * 2u + 1u] = code[2u * ni + 1u];
    }
    if (t_lane == 0u) {
        hq_scales[(uint64_t)pair_idx * (inter >> 5u) + sg_row] = (uint8_t)scale;
    }
}

}  // namespace sioq_cpt

// SINGLE-TOKEN DECODE GATEUP (n_rows == 1): 128 threads/CTA (4-way K split x 1 super-group)
