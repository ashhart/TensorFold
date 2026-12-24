// 4 KiB sh_lut12 + 2 KiB sh_x = 6 KiB smem -> all 432 CTAs (9/SM x 4 warps = 36 warps/SM) run in 1 wave! Grid: (inter

extern "C" __global__ void __launch_bounds__(128, 6) tf_dsv41_sioq_cpt_gateup_dec1(SioqCptUp p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union Dec1Smem {
        int8_t cpt64[64];
        float  x[4][1][128];
        struct {
            float g[4][32];
            float u[4][32];
        } epi;
    };
    alignas(16) __shared__ Dec1Smem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;      // 0..3: (mat=0,kp=0), (mat=0,kp=1), (mat=1,kp=0), (mat=1,kp=1)
    const uint32_t mat = wid >> 1u;      // 0 = w1 (gate), 1 = w3 (up)
    const uint32_t kp = wid & 1u;        // 2-way K-split matching cpt_gateup_dec for 0-ULP n_rows invariance
    const uint32_t lane = tid & 31u;
    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_fp8<128u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<128u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w_base;
    const __half* s_base;
    uint32_t nw;
    if (mat == 0u) {
        sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w_base, s_base, nw);
    } else {
        sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w_base, s_base, nw);
    }
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;
    const uint32_t sm_cur = (mat == 0u) ? (p.scale_modes_packed & 0xFFFFu) : ((p.scale_modes_packed >> 16u) & 0xFFFFu);
    const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
    const uint32_t sb = (mat == 0u) ? p.state_bits_w1 : p.state_bits_w3;
    const uint32_t cb = (mat == 0u) ? p.cb_w1 : p.cb_w3;

    for (int r0 = 0; r0 < count; ++r0) {
        const uint32_t pair_idx = (uint32_t)(first + r0);
        const uint32_t tok_idx = (uint32_t)(p.pair_tok[pair_idx] / (int)p.topk);
        float acc_m = 0.0f;

        // 2x2 (mat x 2-way K-split): runs w1 and w3 in parallel while matching cpt_gateup_dec's exact 2-way K
        for (uint32_t tc = kp; tc < tc_cnt; tc += 2u) {
            sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)tok_idx * p.hidden + tc * 128u, sm.x[wid][0], lane);
            __syncwarp();
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            float sc = sioq_cpt::sioq_trellis_scale_dec(s_base, out_r, p.inter, tr, tc, tc_cnt, sm_cur);
            if (smult != 1.0f) sc *= smult;
            const float4 d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(
                w_base + sg_idx * sg_words, sm.x[wid], sh_lut12, nw, sb, cb, lane);
            acc_m = fmaf(d.x, sc, acc_m);
        }

        __syncthreads();
        if (mat == 0u) sm.epi.g[kp][lane] = acc_m;
        else sm.epi.u[kp][lane] = acc_m;
        __syncthreads();

        if (wid == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            const float wt = p.wts[p.pair_tok[pair_idx]];
            const float gv = sm.epi.g[0][lane] + sm.epi.g[1][lane];
            const float uv = sm.epi.u[0][lane] + sm.epi.u[1][lane];
            const float val = sioq_cpt::ds_swiglu_weighted(gv, uv, p.limit, wt);
            if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr) {
                sioq_cpt::warp_actq32_store(
                    val,
                    p.hq_codes + (uint64_t)pair_idx * p.inter,
                    p.hq_scales + (uint64_t)pair_idx * (p.inter >> 5u),
                    sg_row,
                    lane);
            } else {
                p.act_out[(uint64_t)pair_idx * p.inter + col] = __float2bfloat16_rn(val);
            }
        }
        if (r0 + 1 < count) __syncthreads();
    }
}

// SINGLE-TOKEN DECODE DOWN (n_rows == 1): 128 threads/CTA (4-way K split x 1 super-group) 4 KiB sh_lut12 + 2 KiB sh_x

extern "C" __global__ void __launch_bounds__(128, 7) tf_dsv41_sioq_cpt_down_dec1(SioqCptDown p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w2 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union Dec1DownSmem {
        int8_t cpt64[64];
        float  x[4][1][128];
        float  y[4][32];
    };
    alignas(16) __shared__ Dec1DownSmem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_part = tid >> 5u;  // 0..3
    const uint32_t lane = tid & 31u;
    if (p.cb == 2u) {
        sioq_cpt::init_lut12_fp8<128u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<128u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_e;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_e, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;

    for (int r0 = 0; r0 < count; ++r0) {
        const uint32_t pair_idx = (uint32_t)(first + r0);
        float acc = 0.0f;

        for (uint32_t tc = k_part; tc < tc_cnt; tc += 4u) {
            sioq_cpt::warp_load_bf16_128(p.act + (uint64_t)pair_idx * p.inter + tc * 128u, sm.x[k_part][0], lane);
            __syncwarp();
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            float sc2 = sioq_cpt::sioq_trellis_scale_dec(s2_e, out_r, p.hidden, tr, tc, tc_cnt, p.scale_mode);
            if (p.scale_mult_w2 != 1.0f) sc2 *= p.scale_mult_w2;
            const float4 d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(
                w2_e + sg_idx * sg_words, sm.x[k_part], sh_lut12, nw, p.state_bits, p.cb, lane);
            acc = fmaf(d.x, sc2, acc);
        }

        __syncthreads();
        sm.y[k_part][lane] = acc;
        __syncthreads();

        if (k_part == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            const float val = (sm.y[0][lane] + sm.y[1][lane]) + (sm.y[2][lane] + sm.y[3][lane]);
            p.part[(uint64_t)pair_idx * p.hidden + col] = __float2bfloat16_rn(val);
        }
        if (r0 + 1 < count) __syncthreads();
    }
}

// DECODE KERNELS (64 threads/CTA: 2-way K split x 1 super-group = 32 output rows) Grid: (out_dim / 32, min(nslots,

extern "C" __global__ void __launch_bounds__(64, 8) tf_dsv41_sioq_cpt_gateup_dec(SioqCptUp p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union DecSmem {
        int8_t cpt64[64];
        float x[2][4][128];
        struct {
            float g[2][4][32];
            float u[2][4][32];
        } epi;
    };
    alignas(16) __shared__ DecSmem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_half = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_fp8<64u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<64u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w1_e;
    const __half* s1_e;
    uint32_t nw1;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_e, nw1);
    const uint32_t* w3_e;
    const __half* s3_e;
    uint32_t nw3;
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_e, nw3);
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        const uint32_t r0_idx = (uint32_t)(p.pair_tok[first + r0 + 0] / (int)p.topk);
        const uint32_t r1_idx = (rn >= 2u) ? (uint32_t)(p.pair_tok[first + r0 + 1] / (int)p.topk) : r0_idx;
        const uint32_t r2_idx = (rn >= 3u) ? (uint32_t)(p.pair_tok[first + r0 + 2] / (int)p.topk) : r0_idx;
        const uint32_t r3_idx = (rn >= 4u) ? (uint32_t)(p.pair_tok[first + r0 + 3] / (int)p.topk) : r0_idx;

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

#pragma unroll 1
        for (uint32_t mat = 0u; mat < 2u; ++mat) {
            const uint32_t* w_base = (mat == 0u) ? w1_e : w3_e;
            const __half* s_base = (mat == 0u) ? s1_e : s3_e;
            const uint32_t sm_cur = (mat == 0u) ? sm_w1 : sm_w3;
            const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
            const uint64_t sg_words = (mat == 0u) ? sg_words_1 : sg_words_3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            const uint32_t sb = (mat == 0u) ? p.state_bits_w1 : p.state_bits_w3;
            const uint32_t cb = (mat == 0u) ? p.cb_w1 : p.cb_w3;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (uint32_t tc = k_half; tc < tc_cnt; tc += 2u) {
                const uint32_t k_off = tc * 128u;
                sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r0_idx * p.hidden + k_off, sm.x[k_half][0], lane);
                if (rn >= 2u) sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r1_idx * p.hidden + k_off, sm.x[k_half][1], lane);
                if (rn >= 3u) sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r2_idx * p.hidden + k_off, sm.x[k_half][2], lane);
                if (rn >= 4u) sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r3_idx * p.hidden + k_off, sm.x[k_half][3], lane);
                __syncwarp();

                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
                float sc = sioq_cpt::sioq_trellis_scale_dec(s_base, out_r, p.inter, tr, tc, tc_cnt, sm_cur);
                if (smult != 1.0f) sc *= smult;
                float4 d;
                if (rn == 1u) {
                    d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(w_base + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, sb, cb, lane);
                } else if (rn == 2u) {
                    d = sioq_cpt::trellis_ring128_dot_tile_rn<2u>(w_base + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, sb, cb, lane);
                } else {
                    d = sioq_cpt::trellis_ring128_dot_tile_rn<4u>(w_base + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, sb, cb, lane);
                }
                a0 = fmaf(d.x, sc, a0);
                if (rn >= 2u) a1 = fmaf(d.y, sc, a1);
                if (rn >= 3u) { a2 = fmaf(d.z, sc, a2); a3 = fmaf(d.w, sc, a3); }
            }
            if (mat == 0u) { ag0 = a0; ag1 = a1; ag2 = a2; ag3 = a3; }
            else           { au0 = a0; au1 = a1; au2 = a2; au3 = a3; }
        }

        __syncthreads();
        sm.epi.g[k_half][0][lane] = ag0; sm.epi.u[k_half][0][lane] = au0;
        if (rn >= 2u) { sm.epi.g[k_half][1][lane] = ag1; sm.epi.u[k_half][1][lane] = au1; }
        if (rn >= 3u) { sm.epi.g[k_half][2][lane] = ag2; sm.epi.u[k_half][2][lane] = au2; }
        if (rn >= 4u) { sm.epi.g[k_half][3][lane] = ag3; sm.epi.u[k_half][3][lane] = au3; }
        __syncthreads();

        if (k_half == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                const float wt = p.wts[p.pair_tok[pair_idx]];
                const float gv = sm.epi.g[0][r][lane] + sm.epi.g[1][r][lane];
                const float uv = sm.epi.u[0][r][lane] + sm.epi.u[1][r][lane];
                const float val = sioq_cpt::ds_swiglu_weighted(gv, uv, p.limit, wt);
                if (hot_w2) {
                    sioq_cpt::warp_actq32_store(
                        val,
                        p.hq_codes + (uint64_t)pair_idx * p.inter,
                        p.hq_scales + (uint64_t)pair_idx * (p.inter >> 5u),
                        sg_row,
                        lane);
                } else {
                    p.act_out[(uint64_t)pair_idx * p.inter + col] = __float2bfloat16_rn(val);
                }
            }
        }
        if (r0 + 4 < count) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(64, 10) tf_dsv41_sioq_cpt_down_dec(SioqCptDown p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w2 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union DecSmem {
        int8_t cpt64[64];
        float x[2][4][128];
        float y[2][4][32];
    };
    alignas(16) __shared__ DecSmem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_half = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (p.cb == 2u) {
        sioq_cpt::init_lut12_fp8<64u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<64u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_e;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_e, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint32_t tc = k_half; tc < tc_cnt; tc += 2u) {
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                sioq_cpt::warp_load_bf16_128(p.act + (uint64_t)pair_idx * p.inter + tc * 128u, sm.x[k_half][r], lane);
            }
            __syncwarp();

            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            float sc2 = sioq_cpt::sioq_trellis_scale_dec(s2_e, out_r, p.hidden, tr, tc, tc_cnt, p.scale_mode);
            if (p.scale_mult_w2 != 1.0f) sc2 *= p.scale_mult_w2;
            float4 d;
            if (rn == 1u) {
                d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(w2_e + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, p.state_bits, p.cb, lane);
            } else if (rn == 2u) {
                d = sioq_cpt::trellis_ring128_dot_tile_rn<2u>(w2_e + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, p.state_bits, p.cb, lane);
            } else {
                d = sioq_cpt::trellis_ring128_dot_tile_rn<4u>(w2_e + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, p.state_bits, p.cb, lane);
            }
            a0 = fmaf(d.x, sc2, a0);
            if (rn >= 2u) a1 = fmaf(d.y, sc2, a1);
            if (rn >= 3u) { a2 = fmaf(d.z, sc2, a2); a3 = fmaf(d.w, sc2, a3); }
        }

        __syncthreads();
        sm.y[k_half][0][lane] = a0;
        if (rn >= 2u) sm.y[k_half][1][lane] = a1;
        if (rn >= 3u) sm.y[k_half][2][lane] = a2;
        if (rn >= 4u) sm.y[k_half][3][lane] = a3;
        __syncthreads();

        if (k_half == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                p.part[(uint64_t)pair_idx * p.hidden + col] =
                    __float2bfloat16_rn(sm.y[0][r][lane] + sm.y[1][r][lane]);
            }
        }
        if (r0 + 4 < count) __syncthreads();
    }
}

// PREFILL / BATCHED TENSOR CORE MMA KERNELS (sm_121a BF16 m16n8k16 -> FP32)
