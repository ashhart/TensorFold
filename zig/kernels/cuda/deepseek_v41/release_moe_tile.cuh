// DeepSeek V4.1 release experts: CTA pair tiles through cp.async stages (gathered rows, packed weights, scales).
#pragma once

#include "release_moe.cuh"
#include "release_tile.cuh"

namespace rel {

// BM pairs by BN columns of NB matrices, KG K groups a stage (4 stages): WM x BN/32 warps of RM row tiles.
template <int BM_, int BN_, int NB_, int KG_>
struct ExCfg {
    static constexpr int BM = BM_, NB = NB_, BN = BN_, KG = KG_, ST = 4;
    static constexpr int WM = BM == 16 ? 1 : 2, WN = BN / 32, NT = 32 * WM * WN, RM = BM / 16 / WM;
    static constexpr int AR = 32 * KG, WR = 16 * KG;  // bytes a stage row: codes, packed weights
    static constexpr int A = BM * AR, W = BN * WR, SA = BM * KG, SW = BN * KG;
    static constexpr int NS = SA + NB * SW;
    static constexpr int STAGE = (A + NB * W + NS + 127) & ~127;
    static constexpr int ROWS = BM * 16;
    static constexpr int SMEM = ST * STAGE + ROWS;
    static constexpr int SPT = (NS + NT - 1) / NT;
    static_assert(KG == 4 || KG == 8, "four or eight groups a stage");
};

// A codes row's and a packed weight row's 16-byte chunk c, swizzled so 8- and 4-byte fragment reads do not conflict.
template <int KG>
__device__ __forceinline__ uint32_t a_chunk(int r, int c) {
    return (uint32_t)(r * 32 * KG + ((c ^ ((r & 3) << 1)) << 4));
}
template <int KG>
__device__ __forceinline__ uint32_t w_chunk(int col, int c) {
    const int x = KG == 4 ? ((col >> 1) & 3) : (col & 7);
    return (uint32_t)(col * 16 * KG + ((c ^ x) << 4));
}

// A pair tile's K groups through the stages into acc: row_of(i, codes, scales) names pair i's rows, W at column 0.
template <class C, class RowOf>
__device__ __forceinline__ void ex_cta(float (&acc)[C::NB][C::RM][4][4], RowOf row_of, int npairs,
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
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
    const int stages = (groups + KG - 1) / KG;
    const Lane l = lane_of(tid & 31);
    // scale bytes pass through registers: fetched with a stage's codes, stored once this stage's mmas are issued
    uint32_t sv[C::SPT];
    auto load = [&](int st) {
        const int slot = st % C::ST, g = KG * st, ng = min(KG, groups - g);
        const uint32_t sA = base + slot * C::STAGE;
        for (int i = tid; i < C::BM * 2 * KG; i += C::NT) {
            const int r = i / (2 * KG), c = i % (2 * KG);
            if (c < 2 * ng) cp16(sA + a_chunk<KG>(r, c), rp[r] ? rp[r] + g * 32 + c * 16 : W[0], rp[r] != nullptr);
        }
#pragma unroll
        for (int b = 0; b < C::NB; ++b)
            for (int i = tid; i < C::BN * KG; i += C::NT) {
                const int col = i / KG, c = i % KG;
                const bool ok = col < cvalid;
                if (c < ng) cp16(sA + C::A + b * C::W + w_chunk<KG>(col, c), ok ? W[b] + col * kb + (g + c) * 16 : W[0], ok);
            }
#pragma unroll
        for (int j = 0; j < C::SPT; ++j) {
            const int i = tid + j * C::NT, s = i % KG;
            if (i < C::SA) {
                const uint8_t* row = rs[i / KG];
                sv[j] = (s < ng && row) ? row[g + s] : 127u;
            } else if (i < C::NS) {
                const int b = (i - C::SA) / C::SW, col = ((i - C::SA) % C::SW) / KG;
                sv[j] = (s < ng && col < cvalid) ? WS[b][(long long)col * groups + g + s] : 127u;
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
        cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        cp_wait<C::ST - 2>();
        __syncthreads();
        const int next = st + C::ST - 1;
        if (next < stages) load(next);
        cp_commit();
        const uint8_t* sA = smem + (st % C::ST) * C::STAGE;
        const uint8_t* S = sA + C::A + C::NB * C::W;
        const int steps = min(KG, groups - KG * st);
#pragma unroll
        for (int k = 0; k < KG; ++k) {
            if (k >= steps) break;
            uint32_t a[C::RM][4], sa[C::RM];
#pragma unroll
            for (int i = 0; i < C::RM; ++i) {
                const int r = wrow + 16 * i + l.g, off = (l.t & 1) * 8, c = 2 * k + (l.t >> 1);
                const uint2 lo = *reinterpret_cast<const uint2*>(sA + a_chunk<KG>(r, c) + off);
                const uint2 hi = *reinterpret_cast<const uint2*>(sA + a_chunk<KG>(r + 8, c) + off);
                a[i][0] = lo.x;
                a[i][1] = hi.x;
                a[i][2] = lo.y;
                a[i][3] = hi.y;
                sa[i] = S[(r + ((l.t & 1) << 3)) * KG + k];
            }
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                uint32_t bb[4][2], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = wcol + 8 * j + l.g;
                    expand_e2m1(*reinterpret_cast<const uint32_t*>(sA + C::A + b * C::W + w_chunk<KG>(col, k) + 4 * l.t), bb[j]);
                    sb[j] = S[C::SA + b * C::SW + col * KG + k];
                }
#pragma unroll
                for (int i = 0; i < C::RM; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma_e2m1(acc[b][i][j], a[i], bb[j], sa[i], sb[j]);
            }
        }
        if (next < stages) store(next);
    }
    cp_wait<0>();
    __syncthreads();
}

// CTA tiles first, first + stride, ... over (active slot, BN columns); each loops its slot's BM-pair tiles.
template <class C, class F>
__device__ __forceinline__ void slot_ctas(const int* offs, const int* active, const int* nactive, int n, int first,
                                          int stride, F tile) {
    const int blocks = (n + C::BN - 1) / C::BN, tiles = *nactive * blocks;
    for (int t = first; t < tiles; t += stride) {
        const int slot = active[t / blocks], col0 = (t % blocks) * C::BN;
        const int lo = offs[slot], hi = offs[slot + 1];
        for (int at = lo; at < hi; at += C::BM) tile(slot, at, min(C::BM, hi - at), col0);
    }
}

// The routed gate/up through the stages: a CTA a (slot, BN columns), BM pairs at a time.
template <int BM, int BN, int KG>
__device__ __forceinline__ void gateup_ctas(const RelGateUp& p, uint8_t* smem, int tid, int first, int stride) {
    using C = ExCfg<BM, BN, 2, KG>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const Lane l = lane_of(tid & 31);
    slot_ctas<C>(p.offs, p.active, p.nactive, p.n, first, stride, [&](int slot, int at, int np, int col0) {
        const uint8_t* W[2];
        const uint8_t* WS[2];
        gateup_weights(p, slot, col0, kb, groups, W, WS);
        float acc[2][C::RM][4][4] = {};
        ex_cta<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { gateup_row(p, at, i, c, s); }, np, W, WS, kb,
                  groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
        if (col0 + wcol < p.n) gateup_store<C::RM>(p, acc, at, np, wrow, col0 + wcol, l);
    });
}

// The down through the stages: a CTA a (slot, BN columns), BM pairs at a time.
template <int BM, int BN, int KG>
__device__ __forceinline__ void down_ctas(const RelDown& p, uint8_t* smem, int tid, int first, int stride) {
    using C = ExCfg<BM, BN, 1, KG>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const Lane l = lane_of(tid & 31);
    slot_ctas<C>(p.offs, p.active, p.nactive, p.n, first, stride, [&](int slot, int at, int np, int col0) {
        const uint8_t* W[1];
        const uint8_t* WS[1];
        down_weights(p, slot, col0, kb, groups, W, WS);
        float acc[1][C::RM][4][4] = {};
        ex_cta<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { down_row(p, at, i, c, s); }, np, W, WS, kb,
                  groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
        if (col0 + wcol < p.n) down_store<C::RM>(p, acc, at, np, wrow, col0 + wcol, l);
    });
}

// Packed scale word for a slim single-warp stage (one 8-byte load per row at KG = 8).
template <int KG>
struct ExScaleWord;
template <>
struct ExScaleWord<4> {
    using T = uint32_t;
    static constexpr T ONE = 0x7f7f7f7fu;
};
template <>
struct ExScaleWord<8> {
    using T = uint64_t;
    static constexpr T ONE = 0x7f7f7f7f7f7f7f7full;
};

// Slim single-warp decode tile: BM pairs (<= 8) x 32 columns, NB matrices, KG groups a stage, ST stages.
template <int BM_, int NB_, int KG_, int ST_>
struct ExSlim {
    static constexpr int BM = BM_, BN = 32, NB = NB_, KG = KG_, ST = ST_, NT = 32;
    static constexpr int AR = 32 * KG, WR = 16 * KG;
    static constexpr int A = BM * AR, W = BN * WR;
    static constexpr int NROWS_S = BM + NB * BN;
    static constexpr int NS = NROWS_S * KG;
    static constexpr int STAGE = (A + NB * W + NS + 127) & ~127;
    static constexpr int ROWS = BM * 16;
    static constexpr int SMEM = ST * STAGE + ROWS;
    static constexpr int RPT = (NROWS_S + 31) / 32;
    static_assert(BM <= 8 && (KG == 4 || KG == 8) && ST >= 2, "slim single-warp tile bounds");
};

// Single-warp staged K-group loop (bit-equal to ex_cta: identical ascending mma_e2m1 accumulation order).
template <class C, class RowOf>
__device__ __forceinline__ void ex_cta_slim(float (&acc)[C::NB][1][4][4], RowOf row_of, int npairs,
                                            const uint8_t* const (&W)[C::NB], const uint8_t* const (&WS)[C::NB], int kb,
                                            int groups, int cvalid, uint8_t* smem, int lane) {
    constexpr int KG = C::KG;
    using SWord = typename ExScaleWord<KG>::T;
    constexpr SWord S127 = ExScaleWord<KG>::ONE;
    const uint8_t** rp = reinterpret_cast<const uint8_t**>(smem + C::ST * C::STAGE);
    const uint8_t** rs = rp + C::BM;
    if (lane < C::BM) {
        const uint8_t *c = nullptr, *s = nullptr;
        if (lane < npairs) row_of(lane, c, s);
        rp[lane] = c;
        rs[lane] = s;
    }
    __syncwarp();
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
    const int stages = (groups + KG - 1) / KG;
    const Lane l = lane_of(lane);
    const int a_chunks = npairs * 2 * KG;
    SWord sv[C::RPT];
    auto load_scales = [&](const uint8_t* ptr, int ng) {
        SWord v = S127;
        if (ng == KG && (((uintptr_t)ptr & (sizeof(SWord) - 1)) == 0)) {
            v = *reinterpret_cast<const SWord*>(ptr);
        } else {
            uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
            for (int s = 0; s < ng; ++s) vp[s] = ptr[s];
        }
        return v;
    };
    auto load = [&](int st) {
        const int slot = st % C::ST, g = KG * st, ng = min(KG, groups - g);
        const uint32_t sA = base + slot * C::STAGE;
        for (int i = lane; i < a_chunks; i += 32) {
            const int r = i / (2 * KG), c = i % (2 * KG);
            if (c < 2 * ng) cp16(sA + a_chunk<KG>(r, c), rp[r] + g * 32 + c * 16, true);
        }
        const int c = lane & (KG - 1);
        if (c < ng) {
            constexpr int RSTEP = 32 / KG;
#pragma unroll
            for (int b = 0; b < C::NB; ++b)
#pragma unroll
                for (int r0 = 0; r0 < 32; r0 += RSTEP) {
                    const int col = r0 + (lane / KG);
                    const bool ok = col < cvalid;
                    cp16(sA + C::A + b * C::W + w_chunk<KG>(col, c), ok ? W[b] + (long long)col * kb + (g + c) * 16 : W[0], ok);
                }
        }
#pragma unroll
        for (int j = 0; j < C::RPT; ++j) {
            const int r = lane + j * 32;
            SWord v = S127;
            if (r < C::BM) {
                if (r < npairs) v = load_scales(rs[r] + g, ng);
            } else if (r < C::NROWS_S) {
                const int b = (r - C::BM) >> 5, col = (r - C::BM) & 31;
                const uint8_t* ws = (C::NB > 1 && b != 0) ? WS[C::NB - 1] : WS[0];
                if (col < cvalid) v = load_scales(ws + (long long)col * groups + g, ng);
            }
            sv[j] = v;
        }
    };
    auto store = [&](int st) {
        SWord* S = reinterpret_cast<SWord*>(smem + (st % C::ST) * C::STAGE + C::A + C::NB * C::W);
#pragma unroll
        for (int j = 0; j < C::RPT; ++j) {
            const int r = lane + j * 32;
            if (r < C::NROWS_S) S[r] = sv[j];
        }
    };
    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) {
            load(st);
            store(st);
        }
        cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        cp_wait<C::ST - 2>();
        __syncwarp();
        const int next = st + C::ST - 1;
        if (next < stages) load(next);
        cp_commit();
        const uint8_t* sA = smem + (st % C::ST) * C::STAGE;
        const uint8_t* S = sA + C::A + C::NB * C::W;
        const int steps = min(KG, groups - KG * st);
        const bool lo_ok = l.g < npairs;
        const bool sc_ok = (l.t & 1) == 0 && lo_ok;
#pragma unroll
        for (int k = 0; k < KG; ++k) {
            if (k >= steps) break;
            const int off = (l.t & 1) * 8, c = 2 * k + (l.t >> 1);
            const uint2 lo = lo_ok ? *reinterpret_cast<const uint2*>(sA + a_chunk<KG>(l.g, c) + off) : make_uint2(0, 0);
            const uint32_t a[4] = {lo.x, 0u, lo.y, 0u};
            const uint32_t sa = sc_ok ? S[l.g * KG + k] : 127u;
#pragma unroll
            for (int b = 0; b < C::NB; ++b) {
                uint32_t bb[4][2], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = 8 * j + l.g;
                    expand_e2m1(*reinterpret_cast<const uint32_t*>(sA + C::A + b * C::W + w_chunk<KG>(col, k) + 4 * l.t), bb[j]);
                    sb[j] = S[(C::BM + b * 32 + col) * KG + k];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_e2m1(acc[b][0][j], a, bb[j], sa, sb[j]);
            }
        }
        __syncwarp();
        if (next < stages) store(next);
    }
    cp_wait<0>();
    __syncwarp();
}

// Slim single-warp gate/up decode tiles (KG = 8, BM <= 8).
template <int BM, int KG, int ST>
__device__ __forceinline__ void gateup_slim_ctas(const RelGateUp& p, uint8_t* smem, int lane, int first, int stride) {
    using C = ExSlim<BM, 2, KG, ST>;
    const int groups = p.k >> 5, kb = p.k >> 1;
    const Lane l = lane_of(lane);
    slot_ctas<C>(p.offs, p.active, p.nactive, p.n, first, stride, [&](int slot, int at, int np, int col0) {
        const uint8_t* W[2];
        const uint8_t* WS[2];
        gateup_weights(p, slot, col0, kb, groups, W, WS);
        float acc[2][1][4][4] = {};
        ex_cta_slim<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { gateup_row(p, at, i, c, s); }, np, W, WS, kb,
                       groups, min(32, p.n - col0), smem, lane);
        if (col0 < p.n) gateup_store<1>(p, acc, at, np, 0, col0, l);
    });
}

// Slim single-warp down decode tiles (KG = 8, BM <= 8).
template <int BM, int KG, int ST>
__device__ __forceinline__ void down_slim_ctas(const RelDown& p, uint8_t* smem, int lane, int first, int stride) {
    using C = ExSlim<BM, 1, KG, ST>;
    const int groups = p.k >> 5, kb = p.k >> 1;
    const Lane l = lane_of(lane);
    slot_ctas<C>(p.offs, p.active, p.nactive, p.n, first, stride, [&](int slot, int at, int np, int col0) {
        const uint8_t* W[1];
        const uint8_t* WS[1];
        down_weights(p, slot, col0, kb, groups, W, WS);
        float acc[1][1][4][4] = {};
        ex_cta_slim<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { down_row(p, at, i, c, s); }, np, W, WS, kb,
                       groups, min(32, p.n - col0), smem, lane);
        if (col0 < p.n) down_store<1>(p, acc, at, np, 0, col0, l);
    });
}

}  // namespace rel
