extern "C" __global__ void __launch_bounds__(256, 3) tf_dsv41_sioq_cpt_gateup_fp8_cta(SioqCptUp p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t gx = p.inter >> 6u;
    if (!gx) return;

    uint32_t base = 0u, tile_idx = blockIdx.x;
    int ai_start = 0;
    for (; ai_start < nact; ++ai_start) {
        const int s = p.active[ai_start];
        if (s < 0 || (uint32_t)s >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[s].w1p != nullptr) continue;
        const int c = p.offs[s + 1] - p.offs[s];
        if (c <= 0) continue;
        const uint32_t end = base + (uint32_t)((c + 63) >> 6) * gx;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint8_t  sh_lut[4096];
    union XS { uint8_t cpt64[64]; uint4 x[64][8]; };
    alignas(16) __shared__ XS       sm_x;
    alignas(16) __shared__ uint8_t  sh_xs[64][4];
    alignas(16) __shared__ uint32_t sh_w_raw[2][2][512];
    alignas(16) __shared__ uint32_t sh_w[2][32][32];
    alignas(16) __shared__ uint32_t sh_tok[64];
    struct GuEp { const uint32_t* w[2]; const __half* s[2]; uint32_t nw[2]; };
    alignas(16) __shared__ GuEp     sh_ep;

    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u, r_sg = warp & 1u;
    sioq_cpt::init_lut12_fp8<256u>(sh_lut, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tc_cnt = p.hidden >> 7u, xs_ld = p.hidden >> 5u;
    const uint32_t xr0 = tid >> 3u, xch = tid & 7u, xsr = tid >> 2u, xsk = tid & 3u;

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) continue;
        const int first = p.offs[slot], count = p.offs[slot + 1] - first;
        if (count <= 0) continue;
        const uint32_t end = base + (uint32_t)((count + 63) >> 6) * gx;
        if (tile_idx >= end) { base = end; continue; }

        if (tid == 0u) {
            sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, sh_ep.w[0], sh_ep.s[0], sh_ep.nw[0]);
            sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, sh_ep.w[1], sh_ep.s[1], sh_ep.nw[1]);
        }
        __syncthreads();

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base, rt = loc / gx, bx = loc % gx;
            const int r0 = (int)(rt << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t sg_row = bx * 2u + r_sg, tr = sg_row >> 2u, m0 = warp_m * 16u;
            if (tid < 64u) sh_tok[tid] = (tid < rn) ? (uint32_t)(p.pair_tok[first + r0 + (int)tid] / (int)p.topk) : 0xFFFFFFFFu;
            __syncthreads();

            float acc_g[4][4] = {}, acc_u[4][4] = {};

            sioq_cpt_fp8_tc::cp_async_sgs2(&sh_w_raw[0][0][0], sh_ep.w[0], bx * 2u, 0u, tc_cnt, sh_ep.nw[0], tid);
            rel::cp_commit();
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
#pragma unroll 1
                for (uint32_t mat = 0u; mat < 2u; ++mat) {
                    rel::cp_wait<0>();
                    __syncthreads();
                    bool wait1 = false;
                    if (mat == 0u) {
                        const uint64_t pa = tf_common::l2_evict_last_policy();
                        const uint32_t ko = tc * 128u + xch * 16u;
                        const uint32_t ti0 = sh_tok[xr0], ti1 = sh_tok[xr0 + 32u], tixs = sh_tok[xsr];
                        sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0][xch ^ (xr0 & 7u)], ti0 != 0xFFFFFFFFu ? (p.xq_codes + (uint64_t)ti0 * p.hidden + ko) : p.xq_codes, ti0 != 0xFFFFFFFFu, pa);
                        sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0 + 32u][xch ^ ((xr0 + 32u) & 7u)], ti1 != 0xFFFFFFFFu ? (p.xq_codes + (uint64_t)ti1 * p.hidden + ko) : p.xq_codes, ti1 != 0xFFFFFFFFu, pa);
                        sh_xs[xsr][xsk] = (tixs != 0xFFFFFFFFu) ? __ldg(p.xq_scales + (uint64_t)tixs * xs_ld + tc * 4u + xsk) : 127u;
                        rel::cp_commit();
                        sioq_cpt_fp8_tc::cp_async_sgs2(&sh_w_raw[1][0][0], sh_ep.w[1], bx * 2u, tc, tc_cnt, sh_ep.nw[1], tid);
                        rel::cp_commit();
                        wait1 = true;
                    } else if (tc + 1u < tc_cnt) {
                        sioq_cpt_fp8_tc::cp_async_sgs2(&sh_w_raw[0][0][0], sh_ep.w[0], bx * 2u, tc + 1u, tc_cnt, sh_ep.nw[0], tid);
                        rel::cp_commit();
                    }
                    sioq_cpt_fp8_tc::dequant_sg_fp8_q4_ni(sh_w_raw[mat][r_sg], sh_lut, sh_w[r_sg][lane], sh_ep.nw[mat], warp_m, lane);
                    if (wait1) rel::cp_wait<1>();
                    __syncthreads();
                    if (m0 < rn) {
                        const __half* sb = sh_ep.s[mat];
                        const uint32_t smc = (mat == 0u) ? (p.scale_modes_packed & 0xFFFFu) : (p.scale_modes_packed >> 16u);
                        const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
                        if (mat == 0u) sioq_cpt_fp8_tc::mma_k128_and_fold_1rm<false>(sm_x.x, sh_xs, sh_w[r_sg], m0, lane, sb, p.inter, sg_row, tr, tc, tc_cnt, smc, smult, acc_g);
                        else           sioq_cpt_fp8_tc::mma_k128_and_fold_1rm<false>(sm_x.x, sh_xs, sh_w[r_sg], m0, lane, sb, p.inter, sg_row, tr, tc, tc_cnt, smc, smult, acc_u);
                    }
                }
            }
            const uint32_t gl = lane >> 2u, tl = lane & 3u;
            sioq_cpt_fp8_tc::apply_sup_1rm(acc_g, sh_ep.s[0], sg_row, tl, p.scale_modes_packed & 0xFFFFu, p.scale_mult_w1);
            sioq_cpt_fp8_tc::apply_sup_1rm(acc_u, sh_ep.s[1], sg_row, tl, p.scale_modes_packed >> 16u, p.scale_mult_w3);
            const uint32_t rl = m0 + gl, rh = rl + 8u;
            const bool vl = rl < rn, vh = rh < rn;
            const uint32_t pl = vl ? (uint32_t)(first + r0 + (int)rl) : 0u;
            const uint32_t ph = vh ? (uint32_t)(first + r0 + (int)rh) : 0u;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 0, vl, pl, vl ? p.wts[p.pair_tok[pl]] : 0.0f, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, tl);
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 1, vh, ph, vh ? p.wts[p.pair_tok[ph]] : 0.0f, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, tl);
            __syncthreads();
            tile_idx += gridDim.x;
        }
        base = end;
    }
#else
    (void)p;
#endif
}

// Persistent 1-D CPT-FP8 Down Prefill (BM=64 x BN=128, 256 thr, 2 CTAs/SM, 45,344 B SMEM, 0 B spills).
extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_down_fp8_cta(SioqCptDown p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t gx = p.hidden >> 7u;
    if (!gx) return;

    uint32_t base = 0u, tile_idx = blockIdx.x;
    int ai_start = 0;
    for (; ai_start < nact; ++ai_start) {
        const int s = p.active[ai_start];
        if (s < 0 || (uint32_t)s >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[s].w2p != nullptr) continue;
        const int c = p.offs[s + 1] - p.offs[s];
        if (c <= 0) continue;
        const uint32_t end = base + (uint32_t)((c + 63) >> 6) * gx;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint8_t  sh_lut[4096];
    union XS { uint8_t cpt64[64]; uint4 x[64][8]; };
    alignas(16) __shared__ XS       sm_x;
    alignas(16) __shared__ uint8_t  sh_xs[64][4];
    alignas(16) __shared__ uint32_t sh_w_raw[2][4][512];
    alignas(16) __shared__ uint32_t sh_w[4][32][32];
    struct DnEp { const uint32_t* w2; const __half* s2; uint32_t nw; };
    alignas(16) __shared__ DnEp     sh_ep;

    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = warp >> 2u, r_sg = warp & 3u;
    sioq_cpt::init_lut12_fp8<256u>(sh_lut, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tc_cnt = p.inter >> 7u, xs_ld = p.inter >> 5u;
    const uint32_t xr0 = tid >> 3u, xch = tid & 7u, xsr = tid >> 2u, xsk = tid & 3u;

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) continue;
        const int first = p.offs[slot], count = p.offs[slot + 1] - first;
        if (count <= 0) continue;
        const uint32_t end = base + (uint32_t)((count + 63) >> 6) * gx;
        if (tile_idx >= end) { base = end; continue; }

        if (tid == 0u) {
            sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, sh_ep.w2, sh_ep.s2, sh_ep.nw);
        }
        __syncthreads();

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base, rt = loc / gx, bx = loc % gx;
            const int r0 = (int)(rt << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t tr = bx, sg_row = bx * 4u + r_sg;
            float acc[2][4][4] = {};

            sioq_cpt_fp8_tc::cp_async_sgs4(&sh_w_raw[0][0][0], sh_ep.w2, bx * 4u, 0u, tc_cnt, sh_ep.nw, tid);
            rel::cp_commit();
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                const uint32_t cur = tc & 1u, nxt = cur ^ 1u;
                rel::cp_wait<0>();
                __syncthreads();
                const uint64_t pa = tf_common::l2_evict_last_policy();
                const uint32_t ko = tc * 128u + xch * 16u;
                const bool v0 = xr0 < rn, v1 = (xr0 + 32u) < rn;
                sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0][xch ^ (xr0 & 7u)], v0 ? (p.act_q_codes + (uint64_t)(first + r0 + (int)xr0) * p.inter + ko) : p.act_q_codes, v0, pa);
                sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0 + 32u][xch ^ ((xr0 + 32u) & 7u)], v1 ? (p.act_q_codes + (uint64_t)(first + r0 + (int)(xr0 + 32u)) * p.inter + ko) : p.act_q_codes, v1, pa);
                sh_xs[xsr][xsk] = (xsr < rn) ? __ldg(p.act_q_scales + (uint64_t)(first + r0 + (int)xsr) * xs_ld + tc * 4u + xsk) : 127u;
                rel::cp_commit();
                const bool has_next = (tc + 1u < tc_cnt);
                if (has_next) {
                    sioq_cpt_fp8_tc::cp_async_sgs4(&sh_w_raw[nxt][0][0], sh_ep.w2, bx * 4u, tc + 1u, tc_cnt, sh_ep.nw, tid);
                    rel::cp_commit();
                }
                sioq_cpt_fp8_tc::dequant_sg_fp8_q2_ni(sh_w_raw[cur][r_sg], sh_lut, sh_w[r_sg][lane], sh_ep.nw, warp_m, lane);
                if (has_next) rel::cp_wait<1>(); else rel::cp_wait<0>();
                __syncthreads();
#pragma unroll
                for (uint32_t rm = 0u; rm < 2u; ++rm) {
                    const uint32_t m0 = (warp_m * 2u + rm) * 16u;
                    if (m0 < rn)
                        sioq_cpt_fp8_tc::mma_k128_and_fold_1rm<true>(sm_x.x, sh_xs, sh_w[r_sg], m0, lane, sh_ep.s2, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc[rm]);
                }
            }
            const uint32_t gl = lane >> 2u, tl = lane & 3u, cb = sg_row * 32u + tl * 2u;
            sioq_cpt_fp8_tc::apply_sup_2rm(acc, sh_ep.s2, sg_row, tl, p.scale_mode, p.scale_mult_w2);
#pragma unroll
            for (uint32_t rm = 0u; rm < 2u; ++rm) {
                const uint32_t rl = (warp_m * 2u + rm) * 16u + gl, rh = rl + 8u;
                if (rl < rn) {
                    __nv_bfloat16* d = p.part + (uint64_t)(first + r0 + (int)rl) * p.hidden + cb;
#pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni)
                        *reinterpret_cast<__nv_bfloat162*>(d + ni * 8u) = __floats2bfloat162_rn(acc[rm][ni][0], acc[rm][ni][1]);
                }
                if (rh < rn) {
                    __nv_bfloat16* d = p.part + (uint64_t)(first + r0 + (int)rh) * p.hidden + cb;
#pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni)
                        *reinterpret_cast<__nv_bfloat162*>(d + ni * 8u) = __floats2bfloat162_rn(acc[rm][ni][2], acc[rm][ni][3]);
                }
            }
            __syncthreads();
            tile_idx += gridDim.x;
        }
        base = end;
    }
#else
    (void)p;
#endif
}

// Dedicated CPT-FP8 (cb=2, state_bits=12) M=1 GateUp Decode (128 thr, 4-way K-split, 10,240 B SMEM, 0 B spills, 0-byte
extern "C" __global__ void __launch_bounds__(128, 6) tf_dsv41_sioq_cpt_gateup_dec1_fp8(SioqCptUp p) {
    alignas(16) __shared__ uint16_t sh_lut[4096];
    union S1 { uint8_t cpt64[64]; float x[4][128]; struct { float g[4][32]; float u[4][32]; } epi; };
    alignas(16) __shared__ S1 sm;

    const uint32_t tid = threadIdx.x, wid = tid >> 5u, mat = wid >> 1u, kp = wid & 1u, lane = tid & 31u;
    sioq_cpt::init_lut12_bf16_fp8<128u>(sh_lut, sm.cpt64, tid);
    __syncthreads();
    tf_common::pdl_wait();

    const bool em = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai_u = em ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = em ? blockIdx.y : blockIdx.x;
    if ((int)ai_u >= *p.nactive) { tf_common::pdl_launch(); return; }
    const int slot = p.active[ai_u];
    if (slot < 0 || (uint32_t)slot >= p.nslots) { tf_common::pdl_launch(); return; }
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) { tf_common::pdl_launch(); return; }
    const int first = p.offs[slot], count = p.offs[slot + 1] - first;
    if (count <= 0) { tf_common::pdl_launch(); return; }

    const uint32_t* wb; const __half* sb; uint32_t nw;
    if (mat == 0u) {
        sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, wb, sb, nw);
    } else {
        sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, wb, sb, nw);
    }
    const uint64_t sgw = (uint64_t)nw * 32ull;
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t tc_cnt = p.hidden >> 7u, tr = sg_row >> 2u, out_r = sg_row * 32u + lane;
    const uint32_t smc = (mat == 0u) ? (p.scale_modes_packed & 0xFFFFu) : (p.scale_modes_packed >> 16u);
    const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
    const float supc = (smc == 17u) ? (__half2float(__ldg(sb + out_r)) * (1.0f / 16.0f) * smult) : 1.0f;
    const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

    for (int r0 = 0; r0 < count; ++r0) {
        const uint32_t pair = (uint32_t)(first + r0);
        const uint32_t tok = (uint32_t)(p.pair_tok[pair] / (int)p.topk);
        const float wt = p.wts[p.pair_tok[pair]];
        float a = 0.0f;
        // 2x2 (mat x 2-way K-split): parallel w1/w3 with exact 2-way K-split matching cpt_gateup_dec_fp8 (0-ULP n_rows
        for (uint32_t tc = kp; tc < tc_cnt; tc += 2u) {
            sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)tok * p.hidden + tc * 128u, sm.x[wid], lane);
            __syncwarp();
            const float sc = sioq_cpt_fp8_tc::dec_scale_inner(sb, out_r, p.inter, tr, tc, tc_cnt, smc, supc, smult);
            const float d = sioq_cpt_fp8_tc::cpt12_fp8_dot1_dispatch(wb + ((uint64_t)sg_row * tc_cnt + tc) * sgw, sm.x[wid], sh_lut, nw, lane, pol_wt);
            a = fmaf(d, sc, a);
        }
        __syncthreads();
        if (mat == 0u) sm.epi.g[kp][lane] = a; else sm.epi.u[kp][lane] = a;
        __syncthreads();
        if (wid == 0u) {
            const float g = sm.epi.g[0][lane] + sm.epi.g[1][lane];
            const float u = sm.epi.u[0][lane] + sm.epi.u[1][lane];
            const float y = sioq_cpt::ds_swiglu_weighted(g, u, p.limit, wt);
            p.act_out[(uint64_t)pair * p.inter + out_r] = __float2bfloat16_rn(y);
            if (hot_w2) sioq_cpt::warp_actq32_store(y, p.hq_codes + (uint64_t)pair * p.inter, p.hq_scales + (uint64_t)pair * (p.inter >> 5u), sg_row, lane);
        }
        __syncthreads();
    }
    tf_common::pdl_launch();
}

// Dedicated CPT-FP8 (cb=2, state_bits=12) Multi-Row GateUp Decode (64 thr, 2-way K-split, 6,144 B SMEM, 12 CTAs/SM, 0
extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_gateup_dec_fp8(SioqCptUp p) {
    alignas(16) __shared__ uint8_t sh_lut[4096];
    union S64 {
        uint8_t cpt64[64];
        uint2   x[2][4][32];
        struct { float g[4][32]; float u[4][32]; } epi;
    };
    alignas(16) __shared__ S64 sm;

    const uint32_t tid = threadIdx.x, kp = tid >> 5u, lane = tid & 31u;
    sioq_cpt::init_lut12_fp8<64u>(sh_lut, sm.cpt64, tid);
    __syncthreads();
    tf_common::pdl_wait();

    const bool em = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai_u = em ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = em ? blockIdx.y : blockIdx.x;
    if ((int)ai_u >= *p.nactive) { tf_common::pdl_launch(); return; }
    const int slot = p.active[ai_u];
    if (slot < 0 || (uint32_t)slot >= p.nslots) { tf_common::pdl_launch(); return; }
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) { tf_common::pdl_launch(); return; }
    const int first = p.offs[slot], count = p.offs[slot + 1] - first;
    if (count <= 0) { tf_common::pdl_launch(); return; }

    const uint32_t *w1_e, *w3_e; const __half *s1_e, *s3_e; uint32_t nw1, nw3;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_e, nw1);
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_e, nw3);
    const uint64_t sg_w1 = (uint64_t)nw1 * 32ull, sg_w3 = (uint64_t)nw3 * 32ull;
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t tc_cnt = p.hidden >> 7u, tr = sg_row >> 2u, out_r = sg_row * 32u + lane;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu, sm_w3 = p.scale_modes_packed >> 16u;
    const float sup1 = (sm_w1 == 17u) ? (__half2float(__ldg(s1_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w1) : 1.0f;
    const float sup3 = (sm_w3 == 17u) ? (__half2float(__ldg(s3_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w3) : 1.0f;
    const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        const uint32_t r0i = (uint32_t)(p.pair_tok[first + r0 + 0] / (int)p.topk);
        const uint32_t r1i = (rn >= 2u) ? (uint32_t)(p.pair_tok[first + r0 + 1] / (int)p.topk) : r0i;
        const uint32_t r2i = (rn >= 3u) ? (uint32_t)(p.pair_tok[first + r0 + 2] / (int)p.topk) : r0i;
        const uint32_t r3i = (rn >= 4u) ? (uint32_t)(p.pair_tok[first + r0 + 3] / (int)p.topk) : r0i;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

#pragma unroll 1
        for (uint32_t mat = 0u; mat < 2u; ++mat) {
            const uint32_t* wb = (mat == 0u) ? w1_e : w3_e;
            const __half* sb = (mat == 0u) ? s1_e : s3_e;
            const uint32_t smc = (mat == 0u) ? sm_w1 : sm_w3;
            const float supc = (mat == 0u) ? sup1 : sup3, smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
            const uint64_t sgw = (mat == 0u) ? sg_w1 : sg_w3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t tc = kp; tc < tc_cnt; tc += 2u) {
                const uint32_t ko = tc * 128u;
                sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r0i * p.hidden + ko, sm.x[kp][0], lane);
                if (rn >= 2u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r1i * p.hidden + ko, sm.x[kp][1], lane);
                if (rn >= 3u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r2i * p.hidden + ko, sm.x[kp][2], lane);
                if (rn >= 4u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r3i * p.hidden + ko, sm.x[kp][3], lane);
                __syncwarp();
                const float sc = sioq_cpt_fp8_tc::dec_scale_inner(sb, out_r, p.inter, tr, tc, tc_cnt, smc, supc, smult);
                const uint32_t* sgp = wb + ((uint64_t)sg_row * tc_cnt + tc) * sgw;
                float4 d;
                if (rn == 1u)      d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<1u>(sgp, &sm.x[kp][0][0], sh_lut, nw, lane, pol_wt);
                else if (rn == 2u) d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<2u>(sgp, &sm.x[kp][0][0], sh_lut, nw, lane, pol_wt);
                else               d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<4u>(sgp, &sm.x[kp][0][0], sh_lut, nw, lane, pol_wt);
                a0 = fmaf(d.x, sc, a0);
                if (rn >= 2u) a1 = fmaf(d.y, sc, a1);
                if (rn >= 3u) a2 = fmaf(d.z, sc, a2);
                if (rn >= 4u) a3 = fmaf(d.w, sc, a3);
            }
            if (mat == 0u) { ag0 = a0; ag1 = a1; ag2 = a2; ag3 = a3; }
            else           { au0 = a0; au1 = a1; au2 = a2; au3 = a3; }
        }
        __syncthreads();
        if (kp == 1u) {
            sm.epi.g[0][lane] = ag0; sm.epi.u[0][lane] = au0;
            if (rn >= 2u) { sm.epi.g[1][lane] = ag1; sm.epi.u[1][lane] = au1; }
            if (rn >= 3u) { sm.epi.g[2][lane] = ag2; sm.epi.u[2][lane] = au2; }
            if (rn >= 4u) { sm.epi.g[3][lane] = ag3; sm.epi.u[3][lane] = au3; }
        }
        __syncthreads();
        if (kp == 0u) {
            const float g_arr[4] = { ag0 + sm.epi.g[0][lane], ag1 + sm.epi.g[1][lane], ag2 + sm.epi.g[2][lane], ag3 + sm.epi.g[3][lane] };
            const float u_arr[4] = { au0 + sm.epi.u[0][lane], au1 + sm.epi.u[1][lane], au2 + sm.epi.u[2][lane], au3 + sm.epi.u[3][lane] };
            for (uint32_t j = 0u; j < rn; ++j) {
                const uint32_t pair = (uint32_t)(first + r0 + (int)j);
                const float y = sioq_cpt::ds_swiglu_weighted(g_arr[j], u_arr[j], p.limit, p.wts[p.pair_tok[pair]]);
                p.act_out[(uint64_t)pair * p.inter + out_r] = __float2bfloat16_rn(y);
                if (hot_w2) sioq_cpt::warp_actq32_store(y, p.hq_codes + (uint64_t)pair * p.inter, p.hq_scales + (uint64_t)pair * (p.inter >> 5u), sg_row, lane);
            }
        }
        __syncthreads();
    }
    tf_common::pdl_launch();
}

// Dedicated CPT-FP8 (cb=2, state_bits=12) Down Decode (64 thr, 2-way K-split, 6,144 B SMEM, 12 CTAs/SM, 0 B spills,
extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_down_dec_fp8(SioqCptDown p) {
    alignas(16) __shared__ uint8_t sh_lut[4096];
    union S64 { uint8_t cpt64[64]; uint2 x[2][4][32]; float epi[4][32]; };
    alignas(16) __shared__ S64 sm;

    const uint32_t tid = threadIdx.x, kp = tid >> 5u, lane = tid & 31u;
    sioq_cpt::init_lut12_fp8<64u>(sh_lut, sm.cpt64, tid);
    __syncthreads();
    // Wait for predecessor (rel_group / gateup_dec_fp8) BEFORE reading nactive/active/offs/act!
    tf_common::pdl_wait();

    const bool em = (p.meta_w2 != nullptr);
    const uint32_t ai_u = em ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = em ? blockIdx.y : blockIdx.x;
    if ((int)ai_u >= *p.nactive) { tf_common::pdl_launch(); return; }
    const int slot = p.active[ai_u];
    if (slot < 0 || (uint32_t)slot >= p.nslots) { tf_common::pdl_launch(); return; }
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) { tf_common::pdl_launch(); return; }
    const int first = p.offs[slot], count = p.offs[slot + 1] - first;
    if (count <= 0) { tf_common::pdl_launch(); return; }

    const uint32_t *w2_e; const __half *s2_e; uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_e, nw);
    const uint64_t sgw = (uint64_t)nw * 32ull;
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t tc_cnt = p.inter >> 7u, tr = sg_row >> 2u, out_r = sg_row * 32u + lane;
    const float sup = (p.scale_mode == 17u) ? (__half2float(__ldg(s2_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w2) : 1.0f;

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t tc = kp; tc < tc_cnt; tc += 2u) {
            const uint32_t ko = tc * 128u;
            sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 0) * p.inter + ko, sm.x[kp][0], lane);
            if (rn >= 2u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 1) * p.inter + ko, sm.x[kp][1], lane);
            if (rn >= 3u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 2) * p.inter + ko, sm.x[kp][2], lane);
            if (rn >= 4u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 3) * p.inter + ko, sm.x[kp][3], lane);
            __syncwarp();
            const float sc = sioq_cpt_fp8_tc::dec_scale_inner(s2_e, out_r, p.hidden, tr, tc, tc_cnt, p.scale_mode, sup, p.scale_mult_w2);
            const uint32_t* sgp = w2_e + ((uint64_t)sg_row * tc_cnt + tc) * sgw;
            float4 d;
            if (rn == 1u)      d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<1u>(sgp, &sm.x[kp][0][0], sh_lut, nw, lane, pol_wt);
            else if (rn == 2u) d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<2u>(sgp, &sm.x[kp][0][0], sh_lut, nw, lane, pol_wt);
            else               d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<4u>(sgp, &sm.x[kp][0][0], sh_lut, nw, lane, pol_wt);
            a0 = fmaf(d.x, sc, a0);
            if (rn >= 2u) a1 = fmaf(d.y, sc, a1);
            if (rn >= 3u) a2 = fmaf(d.z, sc, a2);
            if (rn >= 4u) a3 = fmaf(d.w, sc, a3);
        }
        __syncthreads();
        if (kp == 1u) {
            sm.epi[0][lane] = a0;
            if (rn >= 2u) sm.epi[1][lane] = a1;
            if (rn >= 3u) sm.epi[2][lane] = a2;
            if (rn >= 4u) sm.epi[3][lane] = a3;
        }
        __syncthreads();
        if (kp == 0u) {
            const float o[4] = { a0 + sm.epi[0][lane], a1 + sm.epi[1][lane], a2 + sm.epi[2][lane], a3 + sm.epi[3][lane] };
            for (uint32_t j = 0u; j < rn; ++j)
                p.part[(uint64_t)(first + r0 + (int)j) * p.hidden + out_r] = __float2bfloat16_rn(o[j]);
        }
        __syncthreads();
    }
    tf_common::pdl_launch();
}
