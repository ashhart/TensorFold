// CTA-TILED PREFILL / BATCHED TENSOR CORE MMA KERNELS Grid: min(total_tiles_upper, 96) (2 CTAs/SM x 48 SMs on GB10),

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_gateup_cta(SioqCptUp p) {
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t grid_x_cols = p.inter >> 6u;  // inter / 64 (BN=64)
    if (grid_x_cols == 0u) return;

    // Uniform pre-scan: excess CTAs with blockIdx.x >= total_cold_tiles exit before LUT init.
    uint32_t base = 0u;
    int ai_start = 0;
    uint32_t tile_idx = blockIdx.x;
    for (; ai_start < nact; ++ai_start) {
        const int slot = p.active[ai_start];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) continue;
        const int count = p.offs[slot + 1] - p.offs[slot];
        if (count <= 0) continue;
        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t end = base + r_tiles * grid_x_cols;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint16_t sh_lut12_bf16[4096];  //  8 KiB
    union MmaX {
        int8_t cpt64[64];
        uint4  x[64][16];                                 // 16 KiB (swizzled c ^ (r & 7))
    };
    alignas(16) __shared__ MmaX sm_x;
    alignas(16) __shared__ uint4 sh_w[4][2][32][4];       // 16 KiB (swizzled chunk ^ ((row >> 1) & 3))

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3 (each covers 16 token rows -> BM=64)
    const uint32_t r_sg = warp & 1u;      // 0..1 (each covers 32 output rows -> BN=64)

    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_bf16_fp8<256u>(sh_lut12_bf16, reinterpret_cast<uint8_t*>(sm_x.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    const uint32_t ld_r0 = tid >> 4u;  // 0..15
    const uint32_t ld_c  = tid & 15u;  // 0..15 (16 uint4s = 128 BF16s)

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) continue;

        const int first = p.offs[slot];
        const int count = p.offs[slot + 1] - first;
        if (count <= 0) continue;

        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t slot_tiles = r_tiles * grid_x_cols;
        const uint32_t end = base + slot_tiles;
        if (tile_idx >= end) {
            base = end;
            continue;
        }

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
        const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base;
            const uint32_t rtile = loc / grid_x_cols;
            const uint32_t bx = loc % grid_x_cols;
            const int r0 = (int)(rtile << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t tr = bx >> 1u;
            const uint32_t sg_row = bx * 2u + r_sg;

            uint32_t tok_idx[4];
#pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t r = ld_r0 + it * 16u;
                tok_idx[it] = (r < rn) ? (uint32_t)(p.pair_tok[first + r0 + (int)r] / (int)p.topk) : 0xFFFFFFFFu;
            }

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
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t r = ld_r0 + it * 16u;
                    const uint32_t swz_c = ld_c ^ (r & 7u);
                    if (tok_idx[it] != 0xFFFFFFFFu) {
                        sm_x.x[r][swz_c] = __ldg(reinterpret_cast<const uint4*>(
                            p.x + (uint64_t)tok_idx[it] * p.hidden + tc * 128u + ld_c * 8u));
                    } else {
                        sm_x.x[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }

                // W1: Phase 1 dequant (syncs BOTH sm_x and sh_w!), Phase 2 pure MMA
                sioq_cpt::dequant_tile_to_shw(
                    w1_e + sg_idx * sg_words_1, sh_lut12_bf16, sh_w,
                    nw1, p.state_bits_w1, p.cb_w1, warp_m, r_sg, lane);
                __syncthreads();
                sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s1_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w1, p.scale_mult_w1, acc_g);
                __syncthreads();

                // W3: Phase 1 dequant, Phase 2 pure MMA
                sioq_cpt::dequant_tile_to_shw(
                    w3_e + sg_idx * sg_words_3, sh_lut12_bf16, sh_w,
                    nw3, p.state_bits_w3, p.cb_w3, warp_m, r_sg, lane);
                __syncthreads();
                sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s3_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w3, p.scale_mult_w3, acc_u);
                __syncthreads();
            }

            // Direct register-to-global SwiGLU * route_weight epilogue (zero epilogue smem!).
            const uint32_t g_lane = lane >> 2u;
            const uint32_t t_lane = lane & 3u;
            const uint32_t row_lo = warp_m * 16u + g_lane;
            const uint32_t row_hi = row_lo + 8u;
            const uint32_t col_base = sg_row * 32u + t_lane * 2u;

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
            tile_idx += gridDim.x;
        }
        base = end;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_down_cta(SioqCptDown p) {
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t grid_x_cols = p.hidden >> 6u;  // hidden / 64 (BN=64)
    if (grid_x_cols == 0u) return;

    // Uniform pre-scan: excess CTAs with blockIdx.x >= total_cold_tiles exit before LUT init.
    uint32_t base = 0u;
    int ai_start = 0;
    uint32_t tile_idx = blockIdx.x;
    for (; ai_start < nact; ++ai_start) {
        const int slot = p.active[ai_start];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) continue;
        const int count = p.offs[slot + 1] - p.offs[slot];
        if (count <= 0) continue;
        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t end = base + r_tiles * grid_x_cols;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint16_t sh_lut12_bf16[4096];  //  8 KiB
    union MmaX {
        int8_t cpt64[64];
        uint4  x[64][16];                                 // 16 KiB
    };
    alignas(16) __shared__ MmaX sm_x;
    alignas(16) __shared__ uint4 sh_w[4][2][32][4];       // 16 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3
    const uint32_t r_sg = warp & 1u;      // 0..1

    if (p.cb == 2u) {
        sioq_cpt::init_lut12_bf16_fp8<256u>(sh_lut12_bf16, reinterpret_cast<uint8_t*>(sm_x.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tc_cnt = p.inter >> 7u;

    const uint32_t ld_r0 = tid >> 4u;
    const uint32_t ld_c  = tid & 15u;

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) continue;

        const int first = p.offs[slot];
        const int count = p.offs[slot + 1] - first;
        if (count <= 0) continue;

        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t slot_tiles = r_tiles * grid_x_cols;
        const uint32_t end = base + slot_tiles;
        if (tile_idx >= end) {
            base = end;
            continue;
        }

        const uint32_t* w2_e;
        const __half* s2_base;
        uint32_t nw;
        sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_base, nw);
        const uint64_t sg_words = (uint64_t)nw * 32ull;

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base;
            const uint32_t rtile = loc / grid_x_cols;
            const uint32_t bx = loc % grid_x_cols;
            const int r0 = (int)(rtile << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t tr = bx >> 1u;
            const uint32_t sg_row = bx * 2u + r_sg;

            float acc[4][4];
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) acc[ni][c] = 0.0f;

            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t r = ld_r0 + it * 16u;
                    const uint32_t swz_c = ld_c ^ (r & 7u);
                    if (r < rn) {
                        const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                        sm_x.x[r][swz_c] = __ldg(reinterpret_cast<const uint4*>(
                            p.act + (uint64_t)pair_idx * p.inter + tc * 128u + ld_c * 8u));
                    } else {
                        sm_x.x[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }

                sioq_cpt::dequant_tile_to_shw(
                    w2_e + sg_idx * sg_words, sh_lut12_bf16, sh_w,
                    nw, p.state_bits, p.cb, warp_m, r_sg, lane);
                __syncthreads();
                sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s2_base, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc);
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
            tile_idx += gridDim.x;
        }
        base = end;
    }
}

// DEDICATED CPT-FP8 (cb == 2, state_bits == 12) PREFILL FP8 TENSOR CORE KERNELS
