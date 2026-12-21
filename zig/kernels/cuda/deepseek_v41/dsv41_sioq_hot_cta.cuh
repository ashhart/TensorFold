namespace sioq_hot_cta {

// 4-stage cp.async CTA-tiled hot gate/up parallelized over (hot_slot, pair_tile_BM, col0_BN). Cold slots (w1p ==
template <int BM, int BN, int KG>
__device__ __forceinline__ void hot_gateup_ctas(const SioqHotGateUp& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = rel::ExCfg<BM, BN, 2, KG>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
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

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w1p == nullptr || hp.w3p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[2] = {hp.w1p + (long long)col0 * kb, hp.w3p + (long long)col0 * kb};
            const uint8_t* const WS[2] = {hp.w1s + (long long)col0 * groups, hp.w3s + (long long)col0 * groups};
            float acc[2][C::RM][4][4] = {};
            rel::ex_cta<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::gateup_row(rg, at, i, c, s); },
                           np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (col0 + wcol < p.n) rel::gateup_store<C::RM>(rg, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

// 4-stage cp.async CTA-tiled hot down parallelized over (hot_slot, pair_tile_BM, col0_BN). Cold slots (w2p == nullptr)
template <int BM, int BN, int KG>
__device__ __forceinline__ void hot_down_ctas(const SioqHotDown& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = rel::ExCfg<BM, BN, 1, KG>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
    RelDown rd{};
    rd.x = p.x;
    rd.xs = p.xs;
    rd.offs = p.offs;
    rd.active = p.active;
    rd.nactive = p.nactive;
    rd.part = p.part;
    rd.n = p.n;
    rd.k = p.k;

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w2p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[1] = {hp.w2p + (long long)col0 * kb};
            const uint8_t* const WS[1] = {hp.w2s + (long long)col0 * groups};
            float acc[1][C::RM][4][4] = {};
            rel::ex_cta<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::down_row(rd, at, i, c, s); },
                           np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (col0 + wcol < p.n) rel::down_store<C::RM>(rd, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

// S-R4-2 (TF_DS_HOT_PF_CPASYNC=1): High-occupancy L2-hinted cp.async prefill MXFP4 kernels. Solves 1-CTA/SM (69.6 KiB
template <int BM_, int BN_, int NB_, int KG_, int ST_>
struct HotExCfgR4 {
    static constexpr int BM = BM_, BN = BN_, NB = NB_, KG = KG_, ST = ST_;
    static constexpr int WM = BM == 16 ? 1 : 2, WN = BN / 32, NT = 32 * WM * WN, RM = BM / 16 / WM;
    static constexpr int AR = 32 * KG, WR = 16 * KG;
    static constexpr int A = BM * AR, W = BN * WR, SA = BM * KG, SW = BN * KG;
    static constexpr int NS = SA + NB * SW;
    static constexpr int STAGE = (A + NB * W + NS + 127) & ~127;
    static constexpr int ROWS = BM * 16;
    static constexpr int SMEM = ST * STAGE + ROWS;
    static constexpr int SPT = (NS + NT - 1) / NT;
    static_assert(KG == 2 && ST >= 3, "KG=2, ST>=3");
};

// Bank-conflict-free swizzles for KG=2 (64 B/row A = 4 chunks; 32 B/col W = 2 chunks).
__device__ __forceinline__ uint32_t a_chunk_kg2(int r, int c) {
    return (uint32_t)(r * 64 + ((c ^ (r & 2)) << 4));
}

__device__ __forceinline__ uint32_t w_chunk_kg2(int col, int c) {
    return (uint32_t)(col * 32 + ((c ^ ((col >> 2) & 1)) << 4));
}

template <class C, class RowOf>
__device__ __forceinline__ void ex_cta_r4(float (&acc)[C::NB][C::RM][4][4], RowOf row_of, int npairs,
                                          const uint8_t* const (&W)[C::NB], const uint8_t* const (&WS)[C::NB], int kb,
                                          int groups, int cvalid, uint8_t* smem, int tid, int wrow, int wcol) {
    constexpr int KG = C::KG;
    const uint8_t** rp = reinterpret_cast<const uint8_t**>(smem + C::ST * C::STAGE);
    const uint8_t** rs = rp + C::BM;
    if (tid < C::BM) {
        const uint8_t *c = nullptr, *s = nullptr;
        if (tid < npairs) row_of(tid, c, s);
        rp[tid] = c;
        rs[tid] = s;
    }
    __syncthreads();

    const uint64_t pol_act = tf_common::l2_evict_last_policy();
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const int np16 = (npairs + 15) & ~15;
    const int a_chunks = np16 * (2 * KG);
    const int stages = (groups + KG - 1) / KG;
    const rel::Lane l = rel::lane_of(tid & 31);

    uint32_t sv[C::SPT];
    auto load = [&](int st) {
        const int slot = st % C::ST, g = KG * st, ng = min(KG, groups - g);
        uint8_t* sA = smem + slot * C::STAGE;
        for (int i = tid; i < a_chunks; i += C::NT) {
            const int r = i / (2 * KG), c = i % (2 * KG);
            if (c < 2 * ng) {
                const uint8_t* row = rp[r];
                tf_common::cp16_l2(sA + a_chunk_kg2(r, c), row ? (row + g * 32 + c * 16) : W[0], row != nullptr, pol_act);
            }
        }
#pragma unroll
        for (int b = 0; b < C::NB; ++b) {
            for (int i = tid; i < C::BN * KG; i += C::NT) {
                const int col = i / KG, c = i % KG;
                const bool ok = (col < cvalid);
                if (c < ng) {
                    tf_common::cp16_l2(sA + C::A + b * C::W + w_chunk_kg2(col, c),
                                       ok ? (W[b] + (long long)col * kb + (g + c) * 16) : W[0],
                                       ok, pol_wt);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < C::SPT; ++j) {
            const int i = tid + j * C::NT, s = i % KG;
            if (i < C::SA) {
                const int r = i / KG;
                const uint8_t* row = (r < np16) ? rs[r] : nullptr;
                sv[j] = (s < ng && row) ? sioq_hot_l2::ld8_pol(row + g + s, pol_act) : 127u;
            } else if (i < C::NS) {
                const int b = (i - C::SA) / C::SW, col = ((i - C::SA) % C::SW) / KG;
                sv[j] = (s < ng && col < cvalid) ? sioq_hot_l2::ld8_pol(WS[b] + (long long)col * groups + g + s, pol_wt) : 127u;
            }
        }
    };
    auto store = [&](int st) {
        uint8_t* S = smem + (st % C::ST) * C::STAGE + C::A + C::NB * C::W;
#pragma unroll
        for (int j = 0; j < C::SPT; ++j) {
            const int i = tid + j * C::NT;
            if (i < C::NS) S[i] = (uint8_t)sv[j];
        }
    };

    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) {
            load(st);
            store(st);
        }
        rel::cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        rel::cp_wait<C::ST - 2>();
        __syncthreads();
        const int next = st + C::ST - 1;
        if (next < stages) load(next);
        rel::cp_commit();
        if (wrow < npairs) {
            const uint8_t* sA = smem + (st % C::ST) * C::STAGE;
            const uint8_t* S = sA + C::A + C::NB * C::W;
            const int steps = min(KG, groups - KG * st);
#pragma unroll
            for (int k = 0; k < KG; ++k) {
                if (k >= steps) break;
                uint32_t a[C::RM][4], sa[C::RM];
#pragma unroll
                for (int i = 0; i < C::RM; ++i) {
                    if (wrow + 16 * i < npairs) {
                        const int r = wrow + 16 * i + l.g, off = (l.t & 1) * 8, c = 2 * k + (l.t >> 1);
                        const uint2 lo = *reinterpret_cast<const uint2*>(sA + a_chunk_kg2(r, c) + off);
                        const uint2 hi = *reinterpret_cast<const uint2*>(sA + a_chunk_kg2(r + 8, c) + off);
                        a[i][0] = lo.x;
                        a[i][1] = hi.x;
                        a[i][2] = lo.y;
                        a[i][3] = hi.y;
                        sa[i] = S[(r + ((l.t & 1) << 3)) * KG + k];
                    }
                }
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    uint32_t bb[4][2], sb[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = wcol + 8 * j + l.g;
                        rel::expand_e2m1(*reinterpret_cast<const uint32_t*>(sA + C::A + b * C::W + w_chunk_kg2(col, k) + 4 * l.t), bb[j]);
                        sb[j] = S[C::SA + b * C::SW + col * KG + k];
                    }
#pragma unroll
                    for (int i = 0; i < C::RM; ++i) {
                        if (wrow + 16 * i < npairs) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) rel::mma_e2m1(acc[b][i][j], a[i], bb[j], sa[i], sb[j]);
                        }
                    }
                }
            }
        }
        if (next < stages) store(next);
    }
    rel::cp_wait<0>();
    __syncthreads();
}

template <int BM, int BN, int KG, int ST>
__device__ __forceinline__ void hot_gateup_ctas_r4(const SioqHotGateUp& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = HotExCfgR4<BM, BN, 2, KG, ST>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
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

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w1p == nullptr || hp.w3p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[2] = {hp.w1p + (long long)col0 * kb, hp.w3p + (long long)col0 * kb};
            const uint8_t* const WS[2] = {hp.w1s + (long long)col0 * groups, hp.w3s + (long long)col0 * groups};
            float acc[2][C::RM][4][4] = {};
            ex_cta_r4<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::gateup_row(rg, at, i, c, s); },
                         np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (wrow < np && col0 + wcol < p.n) rel::gateup_store<C::RM>(rg, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

template <int BM, int BN, int KG, int ST>
__device__ __forceinline__ void hot_down_ctas_r4(const SioqHotDown& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = HotExCfgR4<BM, BN, 1, KG, ST>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
    RelDown rd{};
    rd.x = p.x;
    rd.xs = p.xs;
    rd.offs = p.offs;
    rd.active = p.active;
    rd.nactive = p.nactive;
    rd.part = p.part;
    rd.n = p.n;
    rd.k = p.k;

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w2p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[1] = {hp.w2p + (long long)col0 * kb};
            const uint8_t* const WS[1] = {hp.w2s + (long long)col0 * groups};
            float acc[1][C::RM][4][4] = {};
            ex_cta_r4<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::down_row(rd, at, i, c, s); },
                         np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (wrow < np && col0 + wcol < p.n) rel::down_store<C::RM>(rd, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

}  // namespace sioq_hot_cta

// S-R2-1 (TF_DS_HOT_CPASYNC=1): 4-stage cp.async CTA-tiled hot expert kernels. Decode (n_rows <= 16): ExCfg<16, 32,
extern "C" __global__ void __launch_bounds__(32) tf_dsv41_sioq_hot_gateup_cta(SioqHotGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_gateup_ctas<16, 32, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(32) tf_dsv41_sioq_hot_down_cta(SioqHotDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_down_ctas<16, 32, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Prefill (n_rows > 16): ExCfg<64, 64, 2/1, 4>, 128 threads, 69,632 / 52,224 B dynamic SMEM (allowDynamicShared).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_gateup_pf(SioqHotGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_gateup_ctas<64, 64, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_down_pf(SioqHotDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_down_ctas<64, 64, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// S-R4-2 (TF_DS_HOT_PF_CPASYNC=1): High-occupancy L2-hinted cp.async prefill hot expert kernels. GateUp:
extern "C" __global__ void __launch_bounds__(128, 2) tf_dsv41_sioq_hot_gateup_pf_r4(SioqHotGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_gateup_ctas_r4<64, 64, 2, 3>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_hot_down_pf_r4(SioqHotDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_down_ctas_r4<64, 128, 2, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Per-layer routing tally for DynaMoE adaptive controller (1 CTA of 256 threads).
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_sioq_tally(SioqTally p) {
    const int nact = *p.nactive;
    for (int i = (int)threadIdx.x; i < nact; i += 256) {
        const int slot = p.active[i];
        if (slot >= 0 && (uint32_t)slot < p.nslots) {
            const int cnt = p.offs[slot + 1] - p.offs[slot];
            if (cnt > 0) {
                atomicAdd(&p.tally[(uint64_t)p.layer * p.nslots + (uint32_t)slot], (uint32_t)cnt);
            }
        }
    }
}
