// 22.25 KiB static smem (4 KiB LUT + 9.25 KiB X + 9.0 KiB W) -> 3-4 CTAs/SM on sm_121a!

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_gateup_fp8(SioqCptUp p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint8_t sh_lut12_fp8[4096];    // 4,096 B
    union Fp8X {
        uint8_t cpt64[64];
        struct {
            uint8_t x[64][144];                           // 9,216 B
            float   xsc[64];                              //   256 B
        } fp8;
    };
    alignas(16) __shared__ Fp8X sm_x;
    alignas(16) __shared__ uint8_t sh_w_fp8[2][32][144];  // 9,216 B (total 22,784 B = 22.25 KiB!)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;
    const uint32_t r_sg = warp & 1u;

    sioq_cpt::init_lut12_fp8<256u>(sh_lut12_fp8, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w1_e;
    const __half* s1_base;
    uint32_t nw1;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_base, nw1);
    const uint32_t* w3_e;
    const __half* s3_base;
    uint32_t nw3;
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_base, nw3);
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        float acc_g[4][4];
        float acc_u[4][4];
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                acc_g[ni][c] = 0.0f;
                acc_u[ni][c] = 0.0f;
            }

        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t r = warp * 8u + it;
                if (r < rn) {
                    const uint32_t ti = (uint32_t)(p.pair_tok[first + r0 + (int)r] / (int)p.topk);
                    sioq_cpt::warp_quant_bf16_128_to_fp8(
                        p.x + (uint64_t)ti * p.hidden + tc * 128u, sm_x.fp8.x[r], &sm_x.fp8.xsc[r], lane);
                } else {
                    *reinterpret_cast<uint32_t*>(&sm_x.fp8.x[r][lane * 4u]) = 0u;
                    if (lane == 0u) sm_x.fp8.xsc[r] = 0.0f;
                }
            }
            sioq_cpt::dequant_tile_to_shw_fp8(w1_e + sg_idx * sg_words_1, sh_lut12_fp8, sh_w_fp8, nw1, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_fp8_and_scale_row(sm_x.fp8.x, sm_x.fp8.xsc, sh_w_fp8, warp_m, r_sg, lane, rn, s1_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w1, p.scale_mult_w1, acc_g);
            __syncthreads();

            sioq_cpt::dequant_tile_to_shw_fp8(w3_e + sg_idx * sg_words_3, sh_lut12_fp8, sh_w_fp8, nw3, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_fp8_and_scale_row(sm_x.fp8.x, sm_x.fp8.xsc, sh_w_fp8, warp_m, r_sg, lane, rn, s3_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w3, p.scale_mult_w3, acc_u);
            __syncthreads();
        }

        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;
        const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

        if (hot_w2) {
            const bool v_lo = row_lo < rn;
            const uint32_t pair_lo = v_lo ? (uint32_t)(first + r0 + (int)row_lo) : 0u;
            const float wt_lo = v_lo ? p.wts[p.pair_tok[pair_lo]] : 0.0f;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 0, v_lo, pair_lo, wt_lo, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);

            const bool v_hi = row_hi < rn;
            const uint32_t pair_hi = v_hi ? (uint32_t)(first + r0 + (int)row_hi) : 0u;
            const float wt_hi = v_hi ? p.wts[p.pair_tok[pair_hi]] : 0.0f;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 1, v_hi, pair_hi, wt_hi, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);
        } else {
            if (row_lo < rn) {
                const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
                const float wt_lo = p.wts[p.pair_tok[pair_lo]];
                __nv_bfloat16* dst_lo = p.act_out + (uint64_t)pair_lo * p.inter + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const float v0 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][0], acc_u[ni][0], p.limit, wt_lo);
                    const float v1 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][1], acc_u[ni][1], p.limit, wt_lo);
                    *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) = __floats2bfloat162_rn(v0, v1);
                }
            }
            if (row_hi < rn) {
                const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
                const float wt_hi = p.wts[p.pair_tok[pair_hi]];
                __nv_bfloat16* dst_hi = p.act_out + (uint64_t)pair_hi * p.inter + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const float v2 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][2], acc_u[ni][2], p.limit, wt_hi);
                    const float v3 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][3], acc_u[ni][3], p.limit, wt_hi);
                    *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) = __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
#else
    (void)p;
#endif
}

extern "C" __global__ void __launch_bounds__(256, 4) tf_dsv41_sioq_cpt_down_fp8(SioqCptDown p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint8_t sh_lut12_fp8[4096];    // 4,096 B
    union Fp8X {
        uint8_t cpt64[64];
        struct {
            uint8_t x[64][144];                           // 9,216 B
            float   xsc[64];                              //   256 B
        } fp8;
    };
    alignas(16) __shared__ Fp8X sm_x;
    alignas(16) __shared__ uint8_t sh_w_fp8[2][32][144];  // 9,216 B (total 22,784 B = 22.25 KiB!)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;
    const uint32_t r_sg = warp & 1u;

    sioq_cpt::init_lut12_fp8<256u>(sh_lut12_fp8, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_base;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_base, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        float acc[4][4];
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) acc[ni][c] = 0.0f;

        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t r = warp * 8u + it;
                if (r < rn) {
                    const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                    sioq_cpt::warp_quant_bf16_128_to_fp8(
                        p.act + (uint64_t)pair_idx * p.inter + tc * 128u, sm_x.fp8.x[r], &sm_x.fp8.xsc[r], lane);
                } else {
                    *reinterpret_cast<uint32_t*>(&sm_x.fp8.x[r][lane * 4u]) = 0u;
                    if (lane == 0u) sm_x.fp8.xsc[r] = 0.0f;
                }
            }
            sioq_cpt::dequant_tile_to_shw_fp8(w2_e + sg_idx * sg_words, sh_lut12_fp8, sh_w_fp8, nw, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_fp8_and_scale_row(sm_x.fp8.x, sm_x.fp8.xsc, sh_w_fp8, warp_m, r_sg, lane, rn, s2_base, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc);
            __syncthreads();
        }

        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;

        if (row_lo < rn) {
            const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
            __nv_bfloat16* dst_lo = p.part + (uint64_t)pair_lo * p.hidden + col_base;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) =
                    __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            }
        }
        if (row_hi < rn) {
            const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
            __nv_bfloat16* dst_hi = p.part + (uint64_t)pair_hi * p.hidden + col_base;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) =
                    __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
            }
        }
    }
#else
    (void)p;
#endif
}

// sm_121a High-Throughput CPT-FP8 (cb=2, state_bits=12) Prefill & Decode Kernels
