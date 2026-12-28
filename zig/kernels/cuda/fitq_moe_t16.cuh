// Fused M=1 entrypoints, TOK=16 table/selfplan/kernels, direct t6 gate_up, and 2-phase M=1 MoE.
#pragma once

// Fused M=1 gate_up: inline rot_2048_8 + u1_w8p1_gu (eliminates rot_2048_8 launch; codes t2..t6).
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_moe_u1_gu_r2048(
    MoePlan p, MoeSide gu, MoeMix mx, const uint16_t* x_in, const uint32_t* isign, int topk, int single_code) {
    __shared__ float sm_f[2048];
    __shared__ int8_t fx[2048];
    __shared__ float famax;
    __shared__ int fsum;
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    if (blockIdx.x == 0) mix10::u1_init_pairs(p, topk);
    const int units = gu.n128 / 128;
    const int pair = int(blockIdx.x) / units;
    const int blk = int(blockIdx.x) - pair * units;
    const int e = p.picks[pair];
    if (e < 0 || e >= p.experts) return;
    if (threadIdx.x < 128) w5_rot2048_4w(x_in, isign, sm_f, fx, &famax, &fsum, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(sm_f);
    const int code = single_code >= 0 ? single_code : int(mx.code[mx.of[e]]);
    const tf_fitq::MoeW mw = gu.w[e];
    switch (code) {
        case 0: mix10::u1_body<tf_fitq::SyAv4f4, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 1: mix10::u1_body<tf_fitq::SyAvT2p5, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 2: mix10::u1_body<tf_fitq::SyAvT3, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 3: mix10::u1_body<tf_fitq::Fq10T3p5Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 4: mix10::u1_body<tf_fitq::Fq10T4Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 5: mix10::u1_body<tf_fitq::Fq10T5Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 6: mix10::u1_body<tf_fitq::Fq10T6Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 8: mix10::u1_body<tf_fitq::Fq20Fq2Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 9: mix10::u1_body<tf_fitq::Fq20Fq2p5Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 10: mix10::u1_body<tf_fitq::Fq20Fq3Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 11: mix10::u1_body<tf_fitq::Fq20Fq6Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 12: mix10::u1_body<tf_fitq::Fq20Fq5p5Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        default: break;
    }
}

// Fused M=1 down (kt=8, I=512, rot_in=256) overlapping SiLU+rot256 with async weight prefetch.
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_moe_u1_dn_kt8_act_r256(
    MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx,
    const uint16_t* hgu, int ldh, const uint32_t* isign, int sstride, int topk, int single_code) {
    using namespace tf_fitq;
    __shared__ uint4 w_smem[6 * 12 * 32];  // 36864 B (reused as sm[8*128] after loads; total 37408 B -> occ=2 sm_86/80)
    __shared__ int8_t fx[512];
    __shared__ float famax;
    __shared__ int fsum;
    __shared__ float r_mx[2];
    __shared__ int r_sum[2];
    const int units = dn.n128 / 128;
    const int pair = int(blockIdx.x) / units;
    const int blk = int(blockIdx.x) - pair * units;
    const int e = p.picks[pair];
    if (e < 0 || e >= p.experts) return;
    const int code = single_code >= 0 ? single_code : int(mx.code[mx.of[e]]);
    const MoeW mw = dn.w[e];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (w < 2) {
        const uint32_t* sg = isign ? (isign + size_t(e) * sstride) : nullptr;
        w5_act_rot256_2w(hgu + size_t(pair) * ldh, sg, fx, &famax, &fsum, r_mx, r_sum);
    } else {
        const int wch = (code == 6 || code == 11) ? 12 : (code == 12) ? 11 : (code == 5) ? 10 : (code == 4) ? 8 : (code == 3) ? 7 : (code == 2 || code == 10) ? 6 : (code == 1 || code == 9) ? 5 : 4;
        const uint4* wp = reinterpret_cast<const uint4*>(mw.w) + (size_t(blk) * 8 + w) * wch * 32 + lane;
        uint4* dst = w_smem + ((w - 2) * 12) * 32 + lane;
        for (int c = 0; c < wch; ++c) cp_async16(dst + c * 32, wp + c * 32, 16);
        cp_async_commit();
    }
    __syncthreads();
    if (w >= 2) cp_async_wait0();
    const float am = famax;
    const int smv = fsum;
    int* sm = reinterpret_cast<int*>(w_smem);
    auto run_code = [&](auto tag) {
        using Dec = typename decltype(tag)::type;
        constexpr int W = Dec::WORDS, WCH = W / 4;
        uint32_t wd[W];
        if (w < 2) {
            const uint4* wp = reinterpret_cast<const uint4*>(mw.w) + (size_t(blk) * 8 + w) * WCH * 32 + lane;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = ldg_stream16(wp + c * 32);
                wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
            }
        } else {
            const uint4* src = w_smem + ((w - 2) * 12) * 32 + lane;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = src[c * 32];
                wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
            }
        }
        __syncthreads();
        w5_dn_kt8_compute_epi<Dec>(dn, pair, blk, mw, wd, fx, am, smv, y, ldy, sm);
    };
    struct Tag0 { using type = SyAv4f4; };
    struct Tag1 { using type = SyAvT2p5; };
    struct Tag2 { using type = SyAvT3; };
    struct Tag3 { using type = Fq10T3p5Gx; };
    struct Tag4 { using type = Fq10T4Gx; };
    struct Tag5 { using type = Fq10T5Gx; };
    struct Tag6 { using type = Fq10T6Gx; };
    struct Tag8 { using type = Fq20Fq2Gx; };
    struct Tag9 { using type = Fq20Fq2p5Gx; };
    struct Tag10 { using type = Fq20Fq3Gx; };
    struct Tag11 { using type = Fq20Fq6Gx; };
    struct Tag12 { using type = Fq20Fq5p5Gx; };
    switch (code) {
        case 0: run_code(Tag0{}); break;
        case 1: run_code(Tag1{}); break;
        case 2: run_code(Tag2{}); break;
        case 3: run_code(Tag3{}); break;
        case 4: run_code(Tag4{}); break;
        case 5: run_code(Tag5{}); break;
        case 6: run_code(Tag6{}); break;
        case 8: run_code(Tag8{}); break;
        case 9: run_code(Tag9{}); break;
        case 10: run_code(Tag10{}); break;
        case 11: run_code(Tag11{}); break;
        case 12: run_code(Tag12{}); break;
        default: break;
    }
}

// Parallel multi-CTA TOK=16 table builder splitting router items into <= 16-token segments.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_pre_tables_t16(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    using namespace tf_fitq;
    const int live = min(p.counts[0], p.nitems);
    const int b = blockIdx.x;
    if (b < 16) {
        const int wid = b * (blockDim.x >> 5) + (threadIdx.x >> 5);
        const int nwarps = 16 * (blockDim.x >> 5);
        const int lane = threadIdx.x & 31;
        for (int i = wid; i < live; i += nwarps) {
            const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
            const bool real = e >= 0 && e < p.experts && cnt > 0;
            for (int j = lane; j < cnt; j += 32) {
                p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
                p.sidx[first + j] = real ? e : 0;
            }
        }
        return;
    }
    const bool is_dn = (b == 17);
    const MoeSide& sd = is_dn ? dn : gu;
    const MoeMix& mx = is_dn ? mx_dn : mx_gu;
    const int sc = is_dn ? single_dn : single_gu;
    uint8_t* codes = is_dn ? codes_dn : codes_gu;
    const int per_u = sd.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < live; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        const int nchunks = take ? ((cnt + 15) >> 4) : 0;
        int tot;
        const int before = base + moe_scan(nchunks, &tot);
        base += tot;
        if (take) {
            const uint8_t cd = sc >= 0 ? uint8_t(sc) : mx.code[mx.of[e]];
            for (int c = 0; c < nchunks; ++c) {
                const int cf = first + 16 * c;
                const int cc = min(16, cnt - 16 * c);
                moe_seg(sd.segs[before + c], sd, sd.w + e, cc, is_dn ? nullptr : (p.tok + cf), is_dn ? cf : 0, cf, (before + c) * per_u);
                codes[before + c] = cd;
            }
        }
    }
    if (threadIdx.x == 0) live_out[is_dn ? 1 : 0] = base;
}

// Single-CTA self-plan + TOK=16 segs/codes builder (grid=1, block=256) for M=2..12 where plansItself is true.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_selfplan_t16(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    using namespace tf_fitq;
    __shared__ int mem[GX_PAIRS];
    __shared__ int tmp[6 * GX_PAIRS];
    const int* items = p.items;
    const int live = min(gx_plan<false>(p, mem, tmp, items), p.nitems);
    gx_pairs(p, items, live, mem);
    const int per_gu = gu.n128 / 128, per_dn = dn.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < live; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = items[3 * i];
            first = items[3 * i + 1];
            cnt = items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) {
            moe_seg(gu.segs[before], gu, gu.w + e, cnt, p.tok + first, 0, first, before * per_gu);
            moe_seg(dn.segs[before], dn, dn.w + e, cnt, nullptr, first, first, before * per_dn);
            codes_gu[before] = single_gu >= 0 ? uint8_t(single_gu) : mx_gu.code[mx_gu.of[e]];
            codes_dn[before] = single_dn >= 0 ? uint8_t(single_dn) : mx_dn.code[mx_dn.of[e]];
        }
    }
    if (threadIdx.x == 0) {
        live_out[0] = base;
        live_out[1] = base;
    }
}

// Unified multi-code (t2..t6) TOK=16 STAGES=3 MoE kernels (21648 B SMEM -> occ=6 sm_80 / occ=4 sm_86, 0 spills).
extern "C" __global__ void __launch_bounds__(128, 6) tf_fitq_moe_pre4_t16_rf(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(16, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAv4f4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 1: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT2p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 2: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT3, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 3: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T3p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 4: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 5: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 6: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T6, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 8: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq2, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 9: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq2p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 10: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq3, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 11: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq6, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 12: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq5p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        default: break;
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) tf_fitq_moe_pre4_t16_out(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u,
    float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(16, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAv4f4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 1: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT2p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 2: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT3, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 3: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T3p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 4: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 5: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 6: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T6, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 8: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq2, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 9: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq2p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 10: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq3, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 11: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq6, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 12: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq20Fq5p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        default: break;
    }
}

// Direct 1-CTA/unit t6 gate_up for small batch sizes (M=2..12).
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_moe_gu_dir_t6(
    const tf_fitq::Seg* __restrict__ segs, const int* __restrict__ live, int per_u) {
    using namespace tf_fitq;
    __shared__ int red[4 * 8 * RSTR];
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const Seg s = segs[si];
    if (s.ntok <= 0) return;
    const int blk = int(blockIdx.x) - si * per_u;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int r0 = 0; r0 < s.ntok; r0 += 8) {
        const int nr = min(8, s.ntok - r0);
        gx_warp<Fq10T6Gx, false>(s, r0, s.ntok, blk, w, s.kt, 4, lane, red + w * 8 * RSTR);
        __syncthreads();
        for (int n = w; n < nr; n += 4) {
            const int row = r0 + n;
            const int off = n * RSTR + ((4 * lane) ^ rsw(n));
            int4 v = *reinterpret_cast<const int4*>(red + off);
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                const int4 q = *reinterpret_cast<const int4*>(red + k * 8 * RSTR + off);
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
            }
            gx_epi(s, blk, row, s.tok_in ? s.tok_in[row] : row, lane, v, nullptr);
        }
        if (r0 + 8 < s.ntok) __syncthreads();
    }
}

// Single-launch 128-CTA 2-phase M=1 MoE body (gu_rot/dn_rot in {2048/256, 128/128}; topk=8, dims=2048, width=512).
template <int GU_ROT, int DN_ROT>
__device__ __forceinline__ void moe_u1_2phase_128_body(
    MoePlan p, MoeSide gu, MoeSide dn, float* __restrict__ y, int ldy,
    MoeMix gu_mx, MoeMix dn_mx, const uint16_t* __restrict__ x_in,
    const uint32_t* __restrict__ gu_isign, const uint32_t* __restrict__ dn_isign, int dn_sstride,
    int topk, int gu_sc, int dn_sc) {
    using namespace tf_fitq;
    __shared__ float sm_f[GU_ROT == 2048 ? 2048 : 512];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    __shared__ unsigned s_done;
    __shared__ int s_do_act;
    int4* sm_red = reinterpret_cast<int4*>(sm_f);
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31;
    const int bid = int(blockIdx.x);
    const int pair = bid >> 4, loc = bid & 15;
    const int gu_blk = loc >> 1, gu_sp = loc & 1, gu_unit = bid >> 1, dn_blk = loc;

    unsigned* cnt_gu = gu.cnt;           // 0..63
    unsigned* rot_rdy = gu.cnt + 128;    // 128B-padded cache-line sync slots (< ks_slots=1024)
    unsigned* k_done_exp = gu.cnt + 160;
    unsigned* exp_gu_dn = gu.cnt + 256;
    unsigned* dn_rdy = gu.cnt + 512;
    unsigned* exp_dn_dn = gu.cnt + 768;

    if (bid == 0) {
        mix10::u1_init_pairs(p, topk);
        if constexpr (GU_ROT == 2048) {
            w5_rot2048_4w(x_in, gu_isign, sm_f, const_cast<int8_t*>(gu.xq),
                          const_cast<float*>(gu.xamax), const_cast<int*>(gu.xsum), r_mx, r_sum);
        } else {
            w5_rot128_4w(x_in, gu_isign, const_cast<int8_t*>(gu.xq),
                         const_cast<float*>(gu.xamax), const_cast<int*>(gu.xsum), r_mx, r_sum);
        }
        __syncthreads();
        if (tid == 0) w6_st_rel_u32(rot_rdy, 1u);
    }

    const int e = p.picks[pair];
    if (e >= 0 && e < p.experts) {
        {
            const unsigned* rptr = (bid == 0) ? nullptr : rot_rdy;
            const MoeW mw = gu.w[e];
            const int k_per = gu.kt >> 1, k0 = gu_sp * k_per, k1 = gu_sp ? gu.kt : k_per;
            const int code = gu_sc >= 0 ? gu_sc : int(gu_mx.code[gu_mx.of[e]]);
            w6_burst_switch_4w(code, mw.w, gu_blk, gu.kt, k0, k1, gu.xq, rptr, w, lane, sm_red);
            if (tid == 0) s_do_act = 0;
            __syncthreads();
            if (w == 0) {
                int4 v = sm_red[lane];
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    const int4 q = sm_red[k * 32 + lane];
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                int* sl = gu.acc + size_t(gu_unit * 2 + gu_sp) * 128;
                w7_st_cg4(sl + 4 * lane, v);
                __threadfence();
                __syncwarp();
                if (lane == 0) s_done = w7_atom_acqrel_u32(cnt_gu + gu_unit, 1u);
                __syncwarp();
                if (s_done == 1u) {
                    if (lane == 0) cnt_gu[gu_unit] = 0u;
                    const int4 q = w7_ld_cg4(gu.acc + size_t(gu_unit * 2 + (1 - gu_sp)) * 128 + 4 * lane);
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                    const int row0 = gu_blk * 128 + 4 * lane;
                    const uint2 sv = row0 < gu.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
                    const float cx = fmul(mw.c, i2f(*gu.xsum)), mg = fmul(*gu.xamax, mw.g);
                    float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                                  epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
                    fwht_out(z, lane, mw.bo);
                    if (row0 < gu.n) {
                        if (mw.osign) {
                            const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                            for (int q2 = 0; q2 < 4; ++q2) z[q2] = fneg_if(z[q2], (sb >> q2) & 1u);
                        }
                        *reinterpret_cast<uint2*>(gu.out + size_t(pair) * gu.ldo + row0) =
                            make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                                       uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
                    }
                    __threadfence();
                    __syncwarp();
                    if (lane == 0 && w7_atom_acqrel_u32(exp_gu_dn + pair * 32, 1u) == 7u) s_do_act = 1;
                }
            }
            __syncthreads();
            if (s_do_act) {
                if (tid < 64) {
                    const uint32_t* sg = dn_isign ? (dn_isign + size_t(e) * dn_sstride) : nullptr;
                    w5_act_rot_2w<DN_ROT>(gu.out + size_t(pair) * gu.ldo, sg,
                                          const_cast<int8_t*>(dn.xq) + size_t(pair) * dn.ldx,
                                          const_cast<float*>(dn.xamax) + pair, const_cast<int*>(dn.xsum) + pair, r_mx, r_sum);
                }
                __syncthreads();
                if (tid == 0) w6_st_rel_u32(dn_rdy + pair * 32, 1u);
            }
        }
        {
            const unsigned* rptr = s_do_act ? nullptr : (dn_rdy + pair * 32);
            const MoeW mw = dn.w[e];
            const int8_t* xrow = dn.xq + size_t(pair) * dn.ldx;
            const int code = dn_sc >= 0 ? dn_sc : int(dn_mx.code[dn_mx.of[e]]);
            w6_burst_switch_4w(code, mw.w, dn_blk, dn.kt, 0, dn.kt, xrow, rptr, w, lane, sm_red);
            __syncthreads();
            if (w == 0) {
                int4 v = sm_red[lane];
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    const int4 q = sm_red[k * 32 + lane];
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                const int row0 = dn_blk * 128 + 4 * lane;
                const uint2 sv = row0 < dn.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
                const float cx = fmul(mw.c, i2f(dn.xsum[pair])), mg = fmul(dn.xamax[pair], mw.g);
                float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                              epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
                fwht_out(z, lane, mw.bo);
                if (row0 < dn.n) {
                    if (mw.osign) {
                        const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                        for (int q2 = 0; q2 < 4; ++q2) z[q2] = fneg_if(z[q2], (sb >> q2) & 1u);
                    }
                    *reinterpret_cast<uint4*>(y + size_t(pair) * ldy + row0) =
                        make_uint4(f2u(bf2f_bits(f2bf_bits(z[0]))), f2u(bf2f_bits(f2bf_bits(z[1]))),
                                   f2u(bf2f_bits(f2bf_bits(z[2]))), f2u(bf2f_bits(f2bf_bits(z[3]))));
                }
            }
        }
    }
    if (tid == 0) {
        if (w7_atom_acqrel_u32(exp_dn_dn + pair * 32, 1u) == 15u) {
            exp_dn_dn[pair * 32] = 0u;
            exp_gu_dn[pair * 32] = 0u;
            dn_rdy[pair * 32] = 0u;
            if (w7_atom_acqrel_u32(k_done_exp, 1u) + 1u == unsigned(topk)) {
                rot_rdy[0] = 0u;
                k_done_exp[0] = 0u;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_moe_u1_2phase_128(
    MoePlan p, MoeSide gu, MoeSide dn, float* __restrict__ y, int ldy,
    MoeMix gu_mx, MoeMix dn_mx, const uint16_t* __restrict__ x_in,
    const uint32_t* __restrict__ gu_isign, const uint32_t* __restrict__ dn_isign, int dn_sstride,
    int topk, int gu_sc, int dn_sc) {
    moe_u1_2phase_128_body<2048, 256>(p, gu, dn, y, ldy, gu_mx, dn_mx, x_in, gu_isign, dn_isign, dn_sstride, topk, gu_sc, dn_sc);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_moe_u1_2phase_128_r128(
    MoePlan p, MoeSide gu, MoeSide dn, float* __restrict__ y, int ldy,
    MoeMix gu_mx, MoeMix dn_mx, const uint16_t* __restrict__ x_in,
    const uint32_t* __restrict__ gu_isign, const uint32_t* __restrict__ dn_isign, int dn_sstride,
    int topk, int gu_sc, int dn_sc) {
    moe_u1_2phase_128_body<128, 128>(p, gu, dn, y, ldy, gu_mx, dn_mx, x_in, gu_isign, dn_isign, dn_sstride, topk, gu_sc, dn_sc);
}
