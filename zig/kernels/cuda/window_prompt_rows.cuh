// window_attention.cu's prompt rows, included inside tf_window_prompt: wattn_rows, its entries, the mbarrier ring.

// ODD: every NaN and infinite value leaves the mma, and the rows that see them add them back at float64's weights.
template <int D, int WARPS, int HPC, int NS, bool ODD, typename... P> // P: empty, or one Pg read as tab[k / tok]
__device__ __forceinline__ bool wattn_rows(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                                           const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                                           int p0, int W, int H, int HK, int G, float scale, int win, int ring,
                                           P... pg) {
    constexpr int C = D / 8, K16 = D / 16, NB = D / 8, RB = WARPS / HPC, THREADS = 32 * WARPS;
    constexpr bool QREG = D <= 128;               // the queries' fragments stay in registers, else in shared memory
    extern __shared__ uint4 wsmem[];
    uint4* slots = wsmem;
    uint4* qs = wsmem + NS * HALF * C;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / HPC, hk = blockIdx.y / groups, hg = blockIdx.y % groups;
    const int row0 = blockIdx.x * 16 * RB, last = min(row0 + 16 * RB, W) - 1;
    const int head = hk * G + hg * HPC + warp % HPC, wrow = row0 + (warp / HPC) * 16;
    // the first tile any row of the block sees: its first row's window start (win 0: key 0)
    const int t0 = win > 0 ? max(p0 + row0 - win + 1, 0) / BN : 0;
    const int tiles = (p0 + last) / BN + 1 - t0, items = 4 * tiles, limit = p0 + W;
    auto stage = [&](int item) {
        const __nv_bfloat16* src = item % 4 < 2 ? kc : vc;
        const int key0 = (t0 + item / 4) * BN + (item % 2) * HALF;
        uint4* dst = slots + (item % NS) * HALF * C;
        for (int i = threadIdx.x; i < HALF * C; i += THREADS) {
            const int key = key0 + i / C;
            const bool in = key < limit;             // past the cache's filled keys: zeros, never read
            if constexpr (sizeof...(P) != 0) {
                const Pg& t = (pg, ...);
                const int k = in ? key : 0;
                const int64_t at = (int64_t)t.tab[k / t.tok] * t.page + ((int64_t)(k % t.tok) * HK + hk) * D;
                cp16z(dst + sw<D>(i / C, i % C), src + at + (i % C) * 8, in);
            } else {
                const int row = in ? (ring > 0 ? key % ring : key) : 0; // a ring keeps key p at row p % ring
                cp16z(dst + sw<D>(i / C, i % C), src + ((int64_t)row * HK + hk) * D + (i % C) * 8, in);
            }
        }
    };
    uint32_t qa[QREG ? K16 : 1][4];
    if constexpr (QREG) {
        const int r0 = wrow + g, r1 = r0 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r0, W - 1) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r1, W - 1) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W ? q1[8 * k + qd + 4] : 0u;
        }
    } else {
        for (int i = threadIdx.x; i < WARPS * 16 * C; i += THREADS) {
            const int w = i / (16 * C), r = (i / C) % 16, row = row0 + (w / HPC) * 16 + r;
            const int hd = hk * G + hg * HPC + w % HPC;
            cp16z(qs + sw<D>(i / C, i % C), q + ((int64_t)min(row, W - 1) * H + hd) * D + (i % C) * 8, row < W);
        }
        commit();
    }
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        if (i < items) stage(i);
        commit();
    }
    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[8][4];
    uint32_t pa[4][4];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + wrow + g, pos1 = pos0 + 8;
    auto take = [&](int it, bool odd) -> const uint4* { // item it's slot, once every thread's copy has landed
        cp_wait<NS - 1>();
        if (odd) attn_odd::clean<D>(slots + (it % NS) * HALF * C, THREADS); // NaN and infinities out of the mma
        __syncthreads();
        return slots + (it % NS) * HALF * C;
    };
    auto done = [&](int it) {                            // the slot is free: stage the item NS ahead into it
        __syncthreads();
        if (it + NS < items) stage(it + NS);
        commit();
    };
    auto scores = [&](float (&s)[4][4], const uint4* sl) {
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t a[4];
            if constexpr (QREG) {
                a[0] = qa[k][0]; a[1] = qa[k][1]; a[2] = qa[k][2]; a[3] = qa[k][3];
            } else {
                ldmatrix4(a, qs + sw<D>(warp * 16 + lane % 16, 2 * k + lane / 16));
            }
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, sl + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(s[n], a, b[0], b[1]);
                    mma0(s[n + 1], a, b[2], b[3]);
                } else {
                    mma(s[n], a, b[0], b[1]);
                    mma(s[n + 1], a, b[2], b[3]);
                }
            }
        }
    };
    auto values = [&](const uint32_t (&pa0)[4], const uint32_t (&pa1)[4], const uint4* sl) {
#pragma unroll
        for (int i = 0; i < NB; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<D>(8 * (mt % 2) + lane % 8, i + mt / 2));
            mma(o[i], pa0, b[0], b[1]);
            mma(o[i + 1], pa0, b[2], b[3]);
        }
#pragma unroll
        for (int i = 0; i < NB; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<D>(16 + 8 * (mt % 2) + lane % 8, i + mt / 2));
            mma(o[i], pa1, b[0], b[1]);
            mma(o[i + 1], pa1, b[2], b[3]);
        }
    };
    for (int t = 0; t < tiles; ++t) {
        const int it = 4 * t;
        scores(*reinterpret_cast<float(*)[4][4]>(&sc[0]), take(it, false));
        done(it);
        scores(*reinterpret_cast<float(*)[4][4]>(&sc[4]), take(it + 1, false));
        done(it + 1);
        {                                                // _tile's fold of the tile's 64 scores
            const int kb = (t0 + t) * BN + 2 * qd;
            const int lo0 = win > 0 ? pos0 - win + 1 : 0, lo1 = win > 0 ? pos1 - win + 1 : 0;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = c >= lo0 && c <= pos0 ? __fmul_rn(sc[n][0], scale) : -INFINITY;
                sc[n][1] = c + 1 >= lo0 && c + 1 <= pos0 ? __fmul_rn(sc[n][1], scale) : -INFINITY;
                sc[n][2] = c >= lo1 && c <= pos1 ? __fmul_rn(sc[n][2], scale) : -INFINITY;
                sc[n][3] = c + 1 >= lo1 && c + 1 <= pos1 ? __fmul_rn(sc[n][3], scale) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            for (int x = 1; x <= 2; x *= 2) {
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
            }
            const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
            const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
            const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
            const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
            float c0[8], c1[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = act0 && c >= lo0 && c <= pos0 ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
                sc[n][1] = act0 && c + 1 >= lo0 && c + 1 <= pos0 ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
                sc[n][2] = act1 && c >= lo1 && c <= pos1 ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
                sc[n][3] = act1 && c + 1 >= lo1 && c + 1 <= pos1 ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
                c0[n] = __fadd_rn(sc[n][0], sc[n][1]);
                c1[n] = __fadd_rn(sc[n][2], sc[n][3]);
            }
            l0 = __fmaf_rn(l0, a0, rowsum(c0));
            l1 = __fmaf_rn(l1, a1, rowsum(c1));
            m0 = n0;
            m1 = n1;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                o[i][0] = __fmul_rn(o[i][0], a0);
                o[i][1] = __fmul_rn(o[i][1], a0);
                o[i][2] = __fmul_rn(o[i][2], a1);
                o[i][3] = __fmul_rn(o[i][3], a1);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
                pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
                pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
                pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
            }
        }
        values(pa[0], pa[1], take(it + 2, ODD));
        done(it + 2);
        values(pa[2], pa[3], take(it + 3, ODD));
        done(it + 3);
    }
    cp_wait<0>();
    const int r0 = wrow + g, r1 = r0 + 8, pw = p0 + wrow;
    if constexpr (!ODD) { // a NaN or infinite output: the block runs again as ODD (finite values: the same bits)
        if (__syncthreads_or(attn_odd::nonfinite_out<NB>(o, r0 < W, r1 < W))) return true;
    } else {
        const auto row = [&](int k) {
            if constexpr (sizeof...(P) != 0) { // a key's page of the stream's table row
                const Pg& t = (pg, ...);
                return vc + (int64_t)t.tab[k / t.tok] * t.page + ((int64_t)(k % t.tok) * HK + hk) * D;
            } else
                return vc + ((int64_t)(ring > 0 ? k % ring : k) * HK + hk) * D;
        };
        const auto krow = [&](int k) {
            if constexpr (sizeof...(P) != 0) {
                const Pg& t = (pg, ...);
                return kc + (int64_t)t.tab[k / t.tok] * t.page + ((int64_t)(k % t.tok) * HK + hk) * D;
            } else
                return kc + ((int64_t)(ring > 0 ? k % ring : k) * HK + hk) * D;
        };
        const auto lo = [&](int r) { return win > 0 ? max(pw + r - win + 1, 0) : 0; };
        const auto vis = [&](int r, int k) { return wrow + r < W && k >= lo(r) && k <= pw + r; };
        const auto each = [&](int r, auto f) { for (int k = lo(r); k <= pw + r; ++k) f(krow(k)); }; // row r's keys
        auto w = attn_odd::weights<D>([&](int r) { return q + ((int64_t)(wrow + r) * H + head) * D; }, each, scale, lane);
        attn_odd::add_back<D>(o, row, krow, t0 * BN, limit, lane, vis, l0, l1, w);
    }
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W)
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + head) * D + d) =
                pack(tdiv(o[i][0], l0), tdiv(o[i][1], l0));
        if (r1 < W)
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + head) * D + d) =
                pack(tdiv(o[i][2], l1), tdiv(o[i][3], l1));
    }
    return false;
}

// A block with a NaN or infinite output, run again with ODD on (out of the common path).
template <int D, int WARPS, int HPC, int NS>
__device__ __noinline__ void wattn_odd(const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                       __nv_bfloat16* out, int p0, int W, int H, int HK, int G, float scale, int win,
                                       int ring) {
    wattn_rows<D, WARPS, HPC, NS, true>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring);
}

template <int D, int WARPS, int HPC, int NS>
__global__ void __launch_bounds__(32 * WARPS, 1)
wattn_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
             const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK,
             int G, float scale, int win, int ring) {
    if (wattn_rows<D, WARPS, HPC, NS, false>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring))
        wattn_odd<D, WARPS, HPC, NS>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring);
}

// The paged prompt rows' run again with ODD on: wattn_odd's arithmetic, its own symbol so wattn_odd keeps its name.
template <int D, int WARPS, int HPC, int NS>
__device__ __noinline__ void wattn_odd_pg(const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                          __nv_bfloat16* out, int p0, int W, int H, int HK, int G, float scale,
                                          int win, int ring, Pg pg) {
    wattn_rows<D, WARPS, HPC, NS, true>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, pg);
}

// wattn_kernel over a stream's pages: kc/vc a layer's region, tab the stream's row of page ids.
template <int D, int WARPS, int HPC, int NS>
__device__ __forceinline__ void wattn_pg(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                                         const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0,
                                         int W, int H, int HK, int G, float scale, int win, int ring,
                                         const int* __restrict__ tab, long long page, int tok) {
    const Pg pg{tab, page, tok, 0};
    if (wattn_rows<D, WARPS, HPC, NS, false>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, pg))
        wattn_odd_pg<D, WARPS, HPC, NS>(q, kc, vc, out, p0, W, H, HK, G, scale, win, ring, pg);
}

// The mbarrier ring of prompt16.cu's lean kernel, for wattn_mb_rows.
__device__ __forceinline__ uint32_t mb_sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(mb_sa(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(mb_sa(b)) : "memory");
}
// the phase completes once this thread's earlier cp.async copies have landed
__device__ __forceinline__ void mb_copies(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(mb_sa(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
#if __CUDA_ARCH__ >= 900
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
#else
        "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n"
#endif
        "@!p bra WAIT_%=;\n}\n" ::"r"(mb_sa(b)),
        "r"(parity) : "memory");
}

// wattn_rows' bits for prompt rows (D 128), no block barrier: ring of NT 64-key slots, LAG ahead; NaN, inf: wattn_odd.
template <int D, int WARPS, int HPC, int NT, int LAG, typename... P>
__device__ __forceinline__ bool wattn_mb_rows(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                                              const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                                              int p0, int W, int H, int HK, int G, float scale, int win, int ring,
                                              P... pg) {
    static_assert(D == 128 && LAG > 0 && LAG < NT, "the queries in registers; the ring copies ahead");
    constexpr int C = D / 8, K16 = D / 16, NB = D / 8, RB = WARPS / HPC, THREADS = 32 * WARPS, TK = 64;
    extern __shared__ uint4 wsmem[];
    uint4* slots = wsmem;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int groups = G / HPC, hk = blockIdx.y / groups, hg = blockIdx.y % groups;
    const int row0 = blockIdx.x * 16 * RB, last = min(row0 + 16 * RB, W) - 1;
    const int head = hk * G + hg * HPC + warp % HPC, wrow = row0 + (warp / HPC) * 16;
    const int t0 = win > 0 ? max(p0 + row0 - win + 1, 0) / BN : 0;
    const int tiles = (p0 + last) / BN + 1 - t0, items = 2 * tiles, limit = p0 + W;
    auto stage = [&](int item) { // item 2t: tile t's K, 2t + 1 its V
        const __nv_bfloat16* src = item % 2 == 0 ? kc : vc;
        const int key0 = (t0 + item / 2) * BN;
        uint4* dst = slots + (item % NT) * TK * C;
        for (int i = threadIdx.x; i < TK * C; i += THREADS) {
            const int key = key0 + i / C;
            const bool in = key < limit;
            if constexpr (sizeof...(P) != 0) {
                const Pg& t = (pg, ...);
                const int k = in ? key : 0;
                const int64_t at = (int64_t)t.tab[k / t.tok] * t.page + ((int64_t)(k % t.tok) * HK + hk) * D;
                cp16z(dst + sw<D>(i / C, i % C), src + at + (i % C) * 8, in);
            } else {
                const int row = in ? (ring > 0 ? key % ring : key) : 0;
                cp16z(dst + sw<D>(i / C, i % C), src + ((int64_t)row * HK + hk) * D + (i % C) * 8, in);
            }
        }
    };
    uint32_t qa[K16][4];
    {
        const int r0 = wrow + g, r1 = r0 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r0, W - 1) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r1, W - 1) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W ? q1[8 * k + qd + 4] : 0u;
        }
    }
    uint64_t* full = reinterpret_cast<uint64_t*>(slots + NT * TK * C);
    uint64_t* empty = full + NT;
    int issued = 0;
    auto load = [&]() { // the next item, once every warp is done with its slot's last one
        const int s = issued % NT;
        if (issued >= NT) mb_wait(&empty[s], (issued / NT - 1) & 1);
        stage(issued);
        mb_copies(&full[s]);
        ++issued;
    };
    if (threadIdx.x == 0)
        for (int s = 0; s < NT; ++s) {
            mb_init(&full[s], THREADS);
            mb_init(&empty[s], WARPS);
        }
    __syncthreads();
    while (issued < NT - LAG && issued < items) load();
    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[8][4];
    uint32_t pa[4][4];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + wrow + g, pos1 = pos0 + 8;
    const int wp0 = p0 + wrow, wp1 = wp0 + 15; // the warp's first and last positions
    auto take = [&](int it) -> const uint4* {
        mb_wait(&full[it % NT], (it / NT) & 1);
        return slots + (it % NT) * TK * C;
    };
    auto done = [&](int it) {
        __syncwarp();
        if (lane == 0) mb_arrive(&empty[it % NT]);
        if (issued < items) load(); // item it + NT - LAG
    };
    auto scores = [&](float (&s)[4][4], const uint4* sl) {
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, sl + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(s[n], qa[k], b[0], b[1]);
                    mma0(s[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(s[n], qa[k], b[0], b[1]);
                    mma(s[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
    };
    auto values = [&](const uint32_t (&pa0)[4], const uint32_t (&pa1)[4], const uint4* sl) {
#pragma unroll
        for (int i = 0; i < NB; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<D>(8 * (mt % 2) + lane % 8, i + mt / 2));
            mma(o[i], pa0, b[0], b[1]);
            mma(o[i + 1], pa0, b[2], b[3]);
        }
#pragma unroll
        for (int i = 0; i < NB; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, sl + sw<D>(16 + 8 * (mt % 2) + lane % 8, i + mt / 2));
            mma(o[i], pa1, b[0], b[1]);
            mma(o[i + 1], pa1, b[2], b[3]);
        }
    };
    for (int t = 0; t < tiles; ++t) {
        const int kb0 = (t0 + t) * BN;
        // warp-uniform: some row of the warp sees a key of the tile (else a no-op); every row sees every key (no mask)
        const bool any = kb0 <= wp1 && (win == 0 || kb0 + BN - 1 >= wp0 - win + 1);
        const bool all = kb0 + BN - 1 <= wp0 && (win == 0 || kb0 >= wp1 - win + 1);
        const uint4* ks = take(2 * t);
        if (any) {
            scores(*reinterpret_cast<float(*)[4][4]>(&sc[0]), ks);
            scores(*reinterpret_cast<float(*)[4][4]>(&sc[4]), ks + 32 * C);
        }
        done(2 * t);
        if (any) {
            const int kb = kb0 + 2 * qd;
            const int lo0 = win > 0 ? pos0 - win + 1 : 0, lo1 = win > 0 ? pos1 - win + 1 : 0;
            float tm0 = -INFINITY, tm1 = -INFINITY;
            if (all) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    sc[n][0] = __fmul_rn(sc[n][0], scale);
                    sc[n][1] = __fmul_rn(sc[n][1], scale);
                    sc[n][2] = __fmul_rn(sc[n][2], scale);
                    sc[n][3] = __fmul_rn(sc[n][3], scale);
                    tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
                }
            } else {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int c = kb + 8 * n;
                    sc[n][0] = c >= lo0 && c <= pos0 ? __fmul_rn(sc[n][0], scale) : -INFINITY;
                    sc[n][1] = c + 1 >= lo0 && c + 1 <= pos0 ? __fmul_rn(sc[n][1], scale) : -INFINITY;
                    sc[n][2] = c >= lo1 && c <= pos1 ? __fmul_rn(sc[n][2], scale) : -INFINITY;
                    sc[n][3] = c + 1 >= lo1 && c + 1 <= pos1 ? __fmul_rn(sc[n][3], scale) : -INFINITY;
                    tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
                }
            }
            for (int x = 1; x <= 2; x *= 2) {
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
            }
            const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
            const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
            const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
            const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
            float c0[8], c1[8];
            if (all) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    sc[n][0] = act0 ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
                    sc[n][1] = act0 ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
                    sc[n][2] = act1 ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
                    sc[n][3] = act1 ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
                    c0[n] = __fadd_rn(sc[n][0], sc[n][1]);
                    c1[n] = __fadd_rn(sc[n][2], sc[n][3]);
                }
            } else {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int c = kb + 8 * n;
                    sc[n][0] = act0 && c >= lo0 && c <= pos0 ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
                    sc[n][1] = act0 && c + 1 >= lo0 && c + 1 <= pos0 ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
                    sc[n][2] = act1 && c >= lo1 && c <= pos1 ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
                    sc[n][3] = act1 && c + 1 >= lo1 && c + 1 <= pos1 ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
                    c0[n] = __fadd_rn(sc[n][0], sc[n][1]);
                    c1[n] = __fadd_rn(sc[n][2], sc[n][3]);
                }
            }
            l0 = __fmaf_rn(l0, a0, rowsum(c0));
            l1 = __fmaf_rn(l1, a1, rowsum(c1));
            m0 = n0;
            m1 = n1;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                o[i][0] = __fmul_rn(o[i][0], a0);
                o[i][1] = __fmul_rn(o[i][1], a0);
                o[i][2] = __fmul_rn(o[i][2], a1);
                o[i][3] = __fmul_rn(o[i][3], a1);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
                pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
                pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
                pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
            }
        }
        const uint4* vs = take(2 * t + 1);
        if (any) {
            values(pa[0], pa[1], vs);
            values(pa[2], pa[3], vs + 32 * C);
        }
        done(2 * t + 1);
    }
    cp_wait<0>();
    const int r0 = wrow + g, r1 = r0 + 8;
    if (__syncthreads_or(attn_odd::nonfinite_out<NB>(o, r0 < W, r1 < W))) return true;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W)
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + head) * D + d) =
                pack(tdiv(o[i][0], l0), tdiv(o[i][1], l0));
        if (r1 < W)
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + head) * D + d) =
                pack(tdiv(o[i][2], l1), tdiv(o[i][3], l1));
    }
    return false;
}
