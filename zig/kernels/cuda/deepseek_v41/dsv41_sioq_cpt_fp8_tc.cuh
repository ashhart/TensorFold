// All kernels verified 0 bytes stack frame / 0 B spills via ptxas -v on sm_121a: - tf_dsv41_sioq_cpt_gateup_fp8_cta:
namespace sioq_cpt_fp8_tc {

__device__ __forceinline__ void cp16_evict(void* dst, const void* src, bool pred, uint64_t pol) {
    tf_common::cp16_l2(dst, src, pred, pol);
}

template <uint32_t NW>
__device__ __forceinline__ uint32_t read_sg_word_smem_ct(const uint32_t* __restrict__ sh_sg, uint32_t lane, uint32_t wi) {
    constexpr uint32_t Q4 = NW & ~3u;
    if (wi < Q4) return sh_sg[((wi >> 2u) << 7u) + lane * 4u + (wi & 3u)];
    constexpr uint32_t Q2 = NW & ~1u;
    if (wi < Q2) return sh_sg[(Q4 << 5u) + lane * 2u + (wi & 1u)];
    return sh_sg[(Q2 << 5u) + lane];
}

// 4-way K-quarter dequant (8 groups/warp) for GateUp 64x64 (4 warp_m x 2 r_sg).
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k32_q4_fp8(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ sh_lut, uint32_t* __restrict__ dst_row32, uint32_t lane)
{
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t swz = ((lane & 7u) << 2u) ^ (lane >> 3u);
    constexpr uint32_t FIRST_WI = (TOTAL_BITS - (G0 * STEP4 + P0)) >> 5u;
    uint32_t cur_wi = FIRST_WI;
    uint32_t w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, FIRST_WI);
    uint32_t w_hi = read_sg_word_smem_ct<NW>(sh_sg, lane, (FIRST_WI + 1u < NW) ? (FIRST_WI + 1u) : 0u);
#pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t base_eb = (G0 + g) * STEP4;
        uint32_t pack4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            if (wi != cur_wi) { w_hi = w_lo; cur_wi = wi; w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, wi); }
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
            pack4 |= (uint32_t)sh_lut[val & 0x0FFFu] << (j * 8u);
        }
        dst_row32[(G0 + g) ^ swz] = pack4;
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_sg_fp8_q4_nw(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t q, uint32_t lane)
{
    if      (q == 0u) dequant_k32_q4_fp8<NW, P0, P1, P2, P3,  0u>(sh_sg, lut, dst, lane);
    else if (q == 1u) dequant_k32_q4_fp8<NW, P0, P1, P2, P3,  8u>(sh_sg, lut, dst, lane);
    else if (q == 2u) dequant_k32_q4_fp8<NW, P0, P1, P2, P3, 16u>(sh_sg, lut, dst, lane);
    else              dequant_k32_q4_fp8<NW, P0, P1, P2, P3, 24u>(sh_sg, lut, dst, lane);
}

__device__ __noinline__ void dequant_sg_fp8_q4_ni(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t nw, uint32_t q, uint32_t lane)
{
    switch (nw) {
        case  4u: dequant_sg_fp8_q4_nw< 4u, 1u, 1u, 1u, 1u>(sh_sg, lut, dst, q, lane); return;
        case  5u: dequant_sg_fp8_q4_nw< 5u, 1u, 1u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  6u: dequant_sg_fp8_q4_nw< 6u, 1u, 2u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  7u: dequant_sg_fp8_q4_nw< 7u, 1u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  8u: dequant_sg_fp8_q4_nw< 8u, 2u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  9u: dequant_sg_fp8_q4_nw< 9u, 2u, 2u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 10u: dequant_sg_fp8_q4_nw<10u, 2u, 3u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 11u: dequant_sg_fp8_q4_nw<11u, 2u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 12u: dequant_sg_fp8_q4_nw<12u, 3u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 13u: dequant_sg_fp8_q4_nw<13u, 3u, 3u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 14u: dequant_sg_fp8_q4_nw<14u, 3u, 4u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 16u: dequant_sg_fp8_q4_nw<16u, 4u, 4u, 4u, 4u>(sh_sg, lut, dst, q, lane); return;
        default: __trap();
    }
}

// 2-way K-half dequant (16 groups/warp, fenced every 4 groups -> 0 B spills) for Down 64x128 (2 warp_m x 4 r_sg).
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k64_q2_fp8(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ sh_lut, uint32_t* __restrict__ dst_row32, uint32_t lane)
{
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t swz = ((lane & 7u) << 2u) ^ (lane >> 3u);
    constexpr uint32_t FIRST_WI = (TOTAL_BITS - (G0 * STEP4 + P0)) >> 5u;
    uint32_t cur_wi = FIRST_WI;
    uint32_t w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, FIRST_WI);
    uint32_t w_hi = read_sg_word_smem_ct<NW>(sh_sg, lane, (FIRST_WI + 1u < NW) ? (FIRST_WI + 1u) : 0u);
#pragma unroll
    for (uint32_t g = 0u; g < 16u; ++g) {
        uint32_t base_eb = (G0 + g) * STEP4;
        uint32_t pack4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            if (wi != cur_wi) { w_hi = w_lo; cur_wi = wi; w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, wi); }
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
            pack4 |= (uint32_t)sh_lut[val & 0x0FFFu] << (j * 8u);
        }
        dst_row32[(G0 + g) ^ swz] = pack4;
        if ((g & 3u) == 3u) asm volatile("" ::: "memory");
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_sg_fp8_q2_nw(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t q, uint32_t lane)
{
    if (q == 0u) dequant_k64_q2_fp8<NW, P0, P1, P2, P3,  0u>(sh_sg, lut, dst, lane);
    else         dequant_k64_q2_fp8<NW, P0, P1, P2, P3, 16u>(sh_sg, lut, dst, lane);
}

__device__ __noinline__ void dequant_sg_fp8_q2_ni(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t nw, uint32_t q, uint32_t lane)
{
    switch (nw) {
        case  4u: dequant_sg_fp8_q2_nw< 4u, 1u, 1u, 1u, 1u>(sh_sg, lut, dst, q, lane); return;
        case  5u: dequant_sg_fp8_q2_nw< 5u, 1u, 1u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  6u: dequant_sg_fp8_q2_nw< 6u, 1u, 2u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  7u: dequant_sg_fp8_q2_nw< 7u, 1u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  8u: dequant_sg_fp8_q2_nw< 8u, 2u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  9u: dequant_sg_fp8_q2_nw< 9u, 2u, 2u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 10u: dequant_sg_fp8_q2_nw<10u, 2u, 3u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 11u: dequant_sg_fp8_q2_nw<11u, 2u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 12u: dequant_sg_fp8_q2_nw<12u, 3u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 13u: dequant_sg_fp8_q2_nw<13u, 3u, 3u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 14u: dequant_sg_fp8_q2_nw<14u, 3u, 4u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 16u: dequant_sg_fp8_q2_nw<16u, 4u, 4u, 4u, 4u>(sh_sg, lut, dst, q, lane); return;
        default: __trap();
    }
}

__device__ __forceinline__ void cp_async_sgs2(
    uint32_t* sh_raw_base, const uint32_t* __restrict__ w_e,
    uint32_t sg0, uint32_t tc, uint32_t tc_cnt, uint32_t nw, uint32_t tid)
{
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t chunks_per_sg = nw * 8u;
    const uint32_t total = chunks_per_sg * 2u;
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    if (tid < total) {
        const uint32_t s = (tid >= chunks_per_sg) ? 1u : 0u;
        const uint32_t ch = tid - s * chunks_per_sg;
        const uint64_t sg_idx = (uint64_t)(sg0 + s) * tc_cnt + tc;
        cp16_evict(sh_raw_base + s * 512u + ch * 4u, w_e + sg_idx * sg_words + ch * 4u, true, pol_wt);
    }
}

__device__ __forceinline__ void cp_async_sgs4(
    uint32_t* sh_raw_base, const uint32_t* __restrict__ w_e,
    uint32_t sg0, uint32_t tc, uint32_t tc_cnt, uint32_t nw, uint32_t tid)
{
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t chunks_per_sg = nw * 8u;
    const uint32_t total = chunks_per_sg * 4u;
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t s = i / chunks_per_sg;
        const uint32_t ch = i - s * chunks_per_sg;
        const uint64_t sg_idx = (uint64_t)(sg0 + s) * tc_cnt + tc;
        cp16_evict(sh_raw_base + s * 512u + ch * 4u, w_e + sg_idx * sg_words + ch * 4u, true, pol_wt);
    }
}

// Block-scaled FP8 Tensor Core MMA (m16n8k32 E4M3 x E4M3 with UE8M0 act scales) + post-MMA scale fold.
template <bool TWO_PASS_NI>
__device__ __forceinline__ void mma_k128_and_fold_1rm(
    const uint4 (* __restrict__ sh_x)[8], const uint8_t (* __restrict__ sh_xs)[4],
    const uint32_t (&sh_w)[32][32], uint32_t m0, uint32_t lane,
    const __half* __restrict__ s_base, uint32_t rows, uint32_t sg_row, uint32_t tr, uint32_t tc, uint32_t tc_cnt,
    uint32_t scale_mode, float scale_mult, float (&acc)[4][4])
{
    const uint32_t g = lane >> 2u, t = lane & 3u, w_g_swz = g << 2u;
    const uint32_t r_lo = m0 + g, r_hi = r_lo + 8u, sa_row = r_lo + ((t & 1u) << 3u);
    const uint32_t x_swz_lo = r_lo & 7u, x_swz_hi = r_hi & 7u;
    constexpr uint32_t NP = TWO_PASS_NI ? 2u : 1u;
    constexpr uint32_t NK = TWO_PASS_NI ? 2u : 4u;

#pragma unroll
    for (uint32_t np = 0u; np < NP; ++np) {
        float tacc[NK][4] = {};
#pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            const uint32_t sa = (uint32_t)sh_xs[sa_row][tk];
            const uint32_t ch0 = tk * 2u, ch1 = ch0 + 1u;
            const uint32_t* x0_lo = reinterpret_cast<const uint32_t*>(&sh_x[r_lo][ch0 ^ x_swz_lo]);
            const uint32_t* x0_hi = reinterpret_cast<const uint32_t*>(&sh_x[r_hi][ch0 ^ x_swz_hi]);
            const uint32_t* x1_lo = reinterpret_cast<const uint32_t*>(&sh_x[r_lo][ch1 ^ x_swz_lo]);
            const uint32_t* x1_hi = reinterpret_cast<const uint32_t*>(&sh_x[r_hi][ch1 ^ x_swz_hi]);
            const uint32_t a[4] = { x0_lo[t], x0_hi[t], x1_lo[t], x1_hi[t] };
            const uint32_t c0 = tk * 8u + t, c1 = c0 + 4u;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                const uint32_t w_swz = w_g_swz ^ ni;
                const uint32_t* wrow = sh_w[ni * 8u + g];
                const uint32_t b[2] = { wrow[c0 ^ w_swz], wrow[c1 ^ w_swz] };
                rel::mma_e4m3(tacc[k], a, b, sa, 127u);
            }
        }
        if (scale_mode == 17u) {
            const uint32_t col_base = sg_row * 32u + t * 2u;
            const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
            const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
            const uint32_t byte_off = tc >> 1u, shift = (tc & 1u) << 2u;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                const uint32_t c0 = col_base + ni * 8u;
                const float q0 = (float)(((__ldg(u4_base + (uint64_t)(c0 + 0u) * u4_bytes + byte_off) >> shift) & 0xFu) + 1u);
                const float q1 = (float)(((__ldg(u4_base + (uint64_t)(c0 + 1u) * u4_bytes + byte_off) >> shift) & 0xFu) + 1u);
                acc[ni][0] = fmaf(tacc[k][0], q0, acc[ni][0]);
                acc[ni][1] = fmaf(tacc[k][1], q1, acc[ni][1]);
                acc[ni][2] = fmaf(tacc[k][2], q0, acc[ni][2]);
                acc[ni][3] = fmaf(tacc[k][3], q1, acc[ni][3]);
            }
        } else if (scale_mode == 16u) {
            const uint32_t col_base = sg_row * 32u + t * 2u;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                const float sc0 = __half2float(__ldg(s_base + (uint64_t)(col_base + ni * 8u + 0u) * tc_cnt + tc)) * scale_mult;
                const float sc1 = __half2float(__ldg(s_base + (uint64_t)(col_base + ni * 8u + 1u) * tc_cnt + tc)) * scale_mult;
                acc[ni][0] = fmaf(tacc[k][0], sc0, acc[ni][0]);
                acc[ni][1] = fmaf(tacc[k][1], sc1, acc[ni][1]);
                acc[ni][2] = fmaf(tacc[k][2], sc0, acc[ni][2]);
                acc[ni][3] = fmaf(tacc[k][3], sc1, acc[ni][3]);
            }
        } else {
            const float sc = __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc)) * scale_mult;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                acc[ni][0] = fmaf(tacc[k][0], sc, acc[ni][0]);
                acc[ni][1] = fmaf(tacc[k][1], sc, acc[ni][1]);
                acc[ni][2] = fmaf(tacc[k][2], sc, acc[ni][2]);
                acc[ni][3] = fmaf(tacc[k][3], sc, acc[ni][3]);
            }
        }
    }
}

__device__ __forceinline__ void apply_sup_1rm(float (&acc)[4][4], const __half* __restrict__ s_base, uint32_t sg_row, uint32_t t, uint32_t sm, float mult) {
    if (sm != 17u) return;
    const uint32_t cb = sg_row * 32u + t * 2u;
    const float k = (1.0f / 16.0f) * mult;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        const float s0 = __half2float(__ldg(s_base + cb + ni * 8u + 0u)) * k;
        const float s1 = __half2float(__ldg(s_base + cb + ni * 8u + 1u)) * k;
        acc[ni][0] *= s0; acc[ni][1] *= s1; acc[ni][2] *= s0; acc[ni][3] *= s1;
    }
}

__device__ __forceinline__ void apply_sup_2rm(float (&acc)[2][4][4], const __half* __restrict__ s_base, uint32_t sg_row, uint32_t t, uint32_t sm, float mult) {
    if (sm != 17u) return;
    const uint32_t cb = sg_row * 32u + t * 2u;
    const float k = (1.0f / 16.0f) * mult;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        const float s0 = __half2float(__ldg(s_base + cb + ni * 8u + 0u)) * k;
        const float s1 = __half2float(__ldg(s_base + cb + ni * 8u + 1u)) * k;
#pragma unroll
        for (uint32_t rm = 0u; rm < 2u; ++rm) {
            acc[rm][ni][0] *= s0; acc[rm][ni][1] *= s1; acc[rm][ni][2] *= s0; acc[rm][ni][3] *= s1;
        }
    }
}

// --- Decode helpers (0 B spills, 0-byte bit-exact parity) ---
__device__ __forceinline__ void warp_load_bf16_128_raw(const __nv_bfloat16* __restrict__ src, uint2* __restrict__ dst_u2, uint32_t lane) {
    dst_u2[lane] = sioq_cpt::ld_u64_evict_last(reinterpret_cast<const uint2*>(src + lane * 4u));
}

template <uint32_t NW>
__device__ __forceinline__ void load_sg_words_evict(const uint32_t* __restrict__ sg_ptr, uint32_t lane, uint32_t (&w)[NW], uint64_t pol) {
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(sg_ptr + off + lane * 4u), "l"(pol));
#else
        v = *reinterpret_cast<const uint4*>(sg_ptr + off + lane * 4u);
#endif
        w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y; w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
        uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                     : "=r"(v.x), "=r"(v.y) : "l"(sg_ptr + off + lane * 2u), "l"(pol));
#else
        v = *reinterpret_cast<const uint2*>(sg_ptr + off + lane * 2u);
#endif
        w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
        uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(v) : "l"(sg_ptr + off + lane), "l"(pol));
#else
        v = sg_ptr[off + lane];
#endif
        w[NW - 1u] = v;
    }
}

__device__ __forceinline__ float dec_scale_inner(
    const __half* __restrict__ s_base, uint32_t out_r, uint32_t rows, uint32_t tr, uint32_t tc, uint32_t tc_cnt,
    uint32_t scale_mode, float sup_div16, float smult)
{
    if (scale_mode == 17u) {
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = sioq_cpt::ld_u8_evict_first(u4_base + (uint64_t)out_r * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? ((uint32_t)(b >> 4u) & 0xFu) : ((uint32_t)b & 0xFu);
        return sup_div16 * (float)(q + 1u);
    }
    return sioq_cpt::sioq_trellis_scale_dec(s_base, out_r, rows, tr, tc, tc_cnt, scale_mode) * smult;
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ float cpt12_fp8_dot1_bf16lut(
    const uint32_t* __restrict__ sg_ptr, const float* __restrict__ sh_x, const uint16_t* __restrict__ sh_lut_bf16,
    uint32_t lane, uint64_t pol)
{
    uint32_t w[NW];
    load_sg_words_evict<NW>(sg_ptr, lane, w, pol);
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(sh_x);
    float acc = 0.0f;
#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        const float4 xv = x4[g];
        uint32_t base_eb = g * STEP4;
        float wv[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            wv[j] = __uint_as_float(((uint32_t)sh_lut_bf16[val & 0x0FFFu]) << 16u);
        }
        acc = fmaf(wv[0], xv.x, acc); acc = fmaf(wv[1], xv.y, acc);
        acc = fmaf(wv[2], xv.z, acc); acc = fmaf(wv[3], xv.w, acc);
    }
    return acc;
}

__device__ __forceinline__ float cpt12_fp8_dot1_dispatch(
    const uint32_t* __restrict__ sg_ptr, const float* __restrict__ sh_x, const uint16_t* __restrict__ sh_lut_bf16,
    uint32_t nw, uint32_t lane, uint64_t pol)
{
    switch (nw) {
        case  4u: return cpt12_fp8_dot1_bf16lut< 4u, 1u, 1u, 1u, 1u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  5u: return cpt12_fp8_dot1_bf16lut< 5u, 1u, 1u, 1u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  6u: return cpt12_fp8_dot1_bf16lut< 6u, 1u, 2u, 1u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  7u: return cpt12_fp8_dot1_bf16lut< 7u, 1u, 2u, 2u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  8u: return cpt12_fp8_dot1_bf16lut< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  9u: return cpt12_fp8_dot1_bf16lut< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 10u: return cpt12_fp8_dot1_bf16lut<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 11u: return cpt12_fp8_dot1_bf16lut<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 12u: return cpt12_fp8_dot1_bf16lut<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 13u: return cpt12_fp8_dot1_bf16lut<13u, 3u, 3u, 3u, 4u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 14u: return cpt12_fp8_dot1_bf16lut<14u, 3u, 4u, 3u, 4u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 16u: return cpt12_fp8_dot1_bf16lut<16u, 4u, 4u, 4u, 4u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        default: __trap();
    }
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint8_t b0, uint8_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t packed = (uint16_t)b0 | ((uint16_t)b1 << 8u);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    return make_float2(sioq_cpt::cpt_fp8_to_f32(b0), sioq_cpt::cpt_fp8_to_f32(b1));
#endif
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_fp8_dot_64_rn(
    const uint32_t* __restrict__ sg_ptr, const uint2* __restrict__ sh_x, const uint8_t* __restrict__ sh_lut_fp8,
    uint32_t lane, uint64_t pol)
{
    uint32_t w[NW];
    load_sg_words_evict<NW>(sg_ptr, lane, w, pol);
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        uint32_t base_eb = g * STEP4;
        uint8_t wb[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            wb[j] = sh_lut_fp8[val & 0x0FFFu];
        }
        const float2 w01 = fp8x2_to_f32x2(wb[0], wb[1]);
        const float2 w23 = fp8x2_to_f32x2(wb[2], wb[3]);
        {
            const uint2 x0 = sh_x[g];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
            o0 = fmaf(w01.x, f0.x, o0); o0 = fmaf(w01.y, f0.y, o0); o0 = fmaf(w23.x, f1.x, o0); o0 = fmaf(w23.y, f1.y, o0);
        }
        if constexpr (RN >= 2u) {
            const uint2 x1 = sh_x[32u + g];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.y));
            o1 = fmaf(w01.x, f0.x, o1); o1 = fmaf(w01.y, f0.y, o1); o1 = fmaf(w23.x, f1.x, o1); o1 = fmaf(w23.y, f1.y, o1);
        }
        if constexpr (RN >= 4u) {
            const uint2 x2 = sh_x[64u + g];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.y));
            o2 = fmaf(w01.x, f0.x, o2); o2 = fmaf(w01.y, f0.y, o2); o2 = fmaf(w23.x, f1.x, o2); o2 = fmaf(w23.y, f1.y, o2);
            const uint2 x3 = sh_x[96u + g];
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x3.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x3.y));
            o3 = fmaf(w01.x, g0.x, o3); o3 = fmaf(w01.y, g0.y, o3); o3 = fmaf(w23.x, g1.x, o3); o3 = fmaf(w23.y, g1.y, o3);
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t RN>
__device__ __forceinline__ float4 cpt12_fp8_dot_64_dispatch(
    const uint32_t* __restrict__ sg_ptr, const uint2* __restrict__ xp, const uint8_t* __restrict__ sh_lut_fp8,
    uint32_t nw, uint32_t lane, uint64_t pol)
{
    switch (nw) {
        case  4u: return cpt12_fp8_dot_64_rn< 4u, 1u, 1u, 1u, 1u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  5u: return cpt12_fp8_dot_64_rn< 5u, 1u, 1u, 1u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  6u: return cpt12_fp8_dot_64_rn< 6u, 1u, 2u, 1u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  7u: return cpt12_fp8_dot_64_rn< 7u, 1u, 2u, 2u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  8u: return cpt12_fp8_dot_64_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  9u: return cpt12_fp8_dot_64_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 10u: return cpt12_fp8_dot_64_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 11u: return cpt12_fp8_dot_64_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 12u: return cpt12_fp8_dot_64_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 13u: return cpt12_fp8_dot_64_rn<13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 14u: return cpt12_fp8_dot_64_rn<14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 16u: return cpt12_fp8_dot_64_rn<16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        default: __trap();
    }
}

}  // namespace sioq_cpt_fp8_tc

// Persistent 1-D CPT-FP8 GateUp Prefill (BM=64 x BN=64, 256 thr, 3 CTAs/SM, 29,232 B SMEM, 0 B spills).
