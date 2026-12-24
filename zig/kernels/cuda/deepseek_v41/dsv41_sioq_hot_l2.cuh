namespace sioq_hot_l2 {

__device__ __forceinline__ uint2 ld64_act(const uint8_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ uint32_t ld32_wt(const uint8_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t ld8_pol(const uint8_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n" : "=r"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return (uint32_t)(*p);
#endif
}

// Single-matrix streaming MXFP4 K-loop: L2::evict_first on weights/scales, L2::evict_last on activations. Exact same
__device__ __forceinline__ void ex_kloop_1mat_l2(
    float (&acc)[4][4],
    const rel::ExRows& r,
    const rel::ExW& w,
    int kb,
    int groups,
    rel::Lane l)
{
    const uint64_t pol_act = tf_common::l2_evict_last_policy();
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint2 z = make_uint2(0u, 0u);
    for (int kg = 0; kg < groups; ++kg) {
        const uint2 lo = r.lo ? ld64_act(r.lo + kg * 32 + 8 * l.t, pol_act) : z;
        const uint2 hi = r.hi ? ld64_act(r.hi + kg * 32 + 8 * l.t, pol_act) : z;
        const uint32_t a[4] = { lo.x, hi.x, lo.y, hi.y };
        const uint8_t* sp = (l.t & 1) ? r.shi : r.slo;
        const uint32_t sa = sp ? ld8_pol(sp + kg, pol_act) : 127u;
        uint32_t bb[4][2], sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long long col = l.g + 8 * j;
            rel::expand_e2m1(ld32_wt(w.w + col * kb + kg * 16 + 4 * l.t, pol_wt), bb[j]);
            sb[j] = ld8_pol(w.s + col * groups + kg, pol_wt);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) rel::mma_e2m1(acc[j], a, bb[j], sa, sb[j]);
    }
}

}  // namespace sioq_hot_l2

// Hot DynaMoE lossless MXFP4 gate+up via sm_121a hardware block-scaled MMA (skips cold slots where w1p == nullptr).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_gateup(SioqHotGateUp p) {
    const rel::Lane l = rel::lane_of(threadIdx.x & 31);
    const int groups = p.k >> 5, kb = p.k >> 1;
    RelGateUp rg{};
    rg.x = p.x;
    rg.x_off = 0;
    rg.x_ld = p.x_ld;
    rg.xs = p.xs;
    rg.xs_off = 0;
    rg.xs_ld = p.xs_ld;
    rg.wts = p.wts;
    rg.pair_tok = p.pair_tok;
    rg.offs = p.offs;
    rg.active = p.active;
    rg.nactive = p.nactive;
    rg.codes = p.codes;
    rg.scales = p.scales;
    rg.n = p.n;
    rg.k = p.k;
    rg.topk = p.topk;

    rel::slot_tiles(p.offs, p.active, p.nactive, p.n, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4,
                    [&](int slot, int first, int npairs, int col0) {
                        const SioqHotExpertPtrs hp = p.hot_table[slot];
                        if (hp.w1p == nullptr) return;
                        rel::ExRows r[1];
                        rel::ex_rows<1>(r, npairs, l,
                                        [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::gateup_row(rg, first, i, c, s); });
                        const rel::ExW w[2] = {
                            {hp.w1p + (long long)col0 * kb, hp.w1s + (long long)col0 * groups},
                            {hp.w3p + (long long)col0 * kb, hp.w3s + (long long)col0 * groups},
                        };
                        float acc[2][1][4][4] = {};
                        if ((p.offs[slot + 1] - p.offs[slot]) <= 16) {
                            sioq_hot_l2::ex_kloop_1mat_l2(acc[0][0], r[0], w[0], kb, groups, l);
                            sioq_hot_l2::ex_kloop_1mat_l2(acc[1][0], r[0], w[1], kb, groups, l);
                        } else {
                            rel::ex_kloop<1, 2>(acc, r, w, kb, groups, 0, groups, l);
                        }
                        rel::gateup_store<1>(rg, acc, first, npairs, 0, col0, l);
                    });
}

// Hot DynaMoE lossless MXFP4 down via sm_121a hardware block-scaled MMA (writes into shared `part` BF16).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_down(SioqHotDown p) {
    const rel::Lane l = rel::lane_of(threadIdx.x & 31);
    const int groups = p.k >> 5, kb = p.k >> 1;
    RelDown rd{};
    rd.x = p.x;
    rd.xs = p.xs;
    rd.offs = p.offs;
    rd.active = p.active;
    rd.nactive = p.nactive;
    rd.part = p.part;
    rd.n = p.n;
    rd.k = p.k;

    rel::slot_tiles(p.offs, p.active, p.nactive, p.n, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4,
                    [&](int slot, int first, int npairs, int col0) {
                        const SioqHotExpertPtrs hp = p.hot_table[slot];
                        if (hp.w2p == nullptr) return;
                        rel::ExRows r[1];
                        rel::ex_rows<1>(r, npairs, l,
                                        [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::down_row(rd, first, i, c, s); });
                        const rel::ExW w[1] = {{hp.w2p + (long long)col0 * kb, hp.w2s + (long long)col0 * groups}};
                        float acc[1][1][4][4] = {};
                        if ((p.offs[slot + 1] - p.offs[slot]) <= 16) {
                            sioq_hot_l2::ex_kloop_1mat_l2(acc[0][0], r[0], w[0], kb, groups, l);
                        } else {
                            rel::ex_kloop<1, 1>(acc, r, w, kb, groups, 0, groups, l);
                        }
                        rel::down_store<1>(rd, acc, first, npairs, 0, col0, l);
                    });
}
