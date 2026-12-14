// FITQ grouped routed expert drivers: gx_body (<= 16 rows), gx_vbody (17+ rows), and SyAvT3 next-job loops.
#pragma once
#include "fitq_grouped_core.cuh"

namespace tf_fitq {

// SyAvT3 uses next-job first k-tile overlap and idle-CTA K-splitting.
template <class Dec> constexpr bool gx_nx = false;
template <> constexpr bool gx_nx<SyAvT3> = true;

template <bool DOWN>
FQ_DEV int gx_items_fs(const MoePlan& p, const MoeSide& m, int units, GxShared& sh) {
    const int live = min(p.counts[0], p.nitems);
    int base = 0;
    const int u0 = blockIdx.x;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
        MoeW mw = {};
        if (real) mw = m.w[e];
        int tot;
        const int before = base + moe_scan(real ? units : 0, &tot);
        base += tot;
        if (i < p.nitems) {
            sh.end[i] = before + (real ? units : 0);
            sh.e[i] = real ? e : -1;
            sh.first[i] = first;
            sh.cnt[i] = real ? cnt : 0;
        }
        if (real && u0 >= before && u0 < before + units) {
            moe_seg(sh.seg[0], m, &mw, cnt, DOWN ? nullptr : sh.tok[0], DOWN ? first : 0, first, before);
            if (!DOWN)
                for (int j = 0; j < cnt; ++j) sh.tok[0][j] = p.members[first + j] / p.slots;
        }
    }
    __syncthreads();
    return base;
}

// Next-job loop: each warp issues its next unit/slice first k-tile before the epilogue.
template <class Dec, bool DOWN>
FQ_DEV void gx_body_nx(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy, GxShared& sh, int* red) {
    constexpr int PL = 8 * RSTR, W = Dec::WORDS, WCH = W / 4, KSTEP = GX_WARPS;
    static_assert(W <= 32, "two tiles in flight");
    const int units = m.n128 / 128;
    const int total = gx_items_fs<DOWN>(p, m, units, sh);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if (!DOWN && blockIdx.x == 0) gx_pairs(p, p.items, min(p.counts[0], p.nitems), p.members);
    int si = 0;
    auto item_of = [&](int u, int i) { while (u >= sh.end[i]) ++i; return i; };
    auto fill = [&](int i, int b) {
        const int e = sh.e[i], first = sh.first[i], cnt = sh.cnt[i];
        if (tid == 0) moe_seg(sh.seg[b], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[b], DOWN ? first : 0, first, sh.end[i] - units);
        if (!DOWN && tid < cnt) sh.tok[b][tid] = p.members[first + tid] / p.slots;
    };
    uint32_t wd[2][W];
    uint4 bq[2];
    const uint4* base = nullptr;
    const int8_t* xp = nullptr;
    int kt1 = 0;
    auto job = [&](const Seg& s, int r0, int blk) {
        const int slot = r0 + g;
        xp = slot < s.ntok ? s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t : fq_zero_x + 16 * t;
        base = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * WCH * 32 + lane;
        kt1 = s.kt;
        if (w < kt1) {
            const uint4* q = base + size_t(w) * WCH * 32;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = ldg_stream16(q + c * 32);
                wd[0][4 * c] = v.x; wd[0][4 * c + 1] = v.y; wd[0][4 * c + 2] = v.z; wd[0][4 * c + 3] = v.w;
            }
            bq[0] = ldg_b16(xp + w * KSPAN);
        }
    };
    auto load = [&](int kt, uint32_t (&wr)[W], uint4& b) {
        const uint4* q = base + size_t(kt) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(q + c * 32);
            wr[4 * c] = v.x; wr[4 * c + 1] = v.y; wr[4 * c + 2] = v.z; wr[4 * c + 3] = v.w;
        }
        b = ldg_b16(xp + kt * KSPAN);
    };
    auto run = [&](int* rd) {
        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] = 0;
        auto compute = [&](const uint32_t (&wr)[W], const uint4& b) {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int j = 0; j < FJ; ++j) {
                    uint32_t a[4];
                    tile_regs<Dec>(wr, j, f, a);
                    mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        };
#pragma unroll 1
        for (int kt = w; kt < kt1; kt += 2 * KSTEP) {
            const int k2 = kt + KSTEP;
            if (k2 < kt1) load(k2, wd[1], bq[1]);
            compute(wd[0], bq[0]);
            if (k2 < kt1) {
                if (k2 + KSTEP < kt1) load(k2 + KSTEP, wd[0], bq[0]);
                compute(wd[1], bq[1]);
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 2 * t + c;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(rd + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                    make_int4(acc[2 * q][c], acc[2 * q][2 + c], acc[2 * q + 1][c], acc[2 * q + 1][2 + c]);
        }
    };
    int u = blockIdx.x, b = 0;
    if (u < total) {
        si = item_of(u, si);
        job(sh.seg[0], 0, u - sh.seg[0].unit0);
    }
    for (; u < total; u += gridDim.x, b ^= 1) {
        const Seg& s = sh.seg[b];
        const int nt = s.ntok, blk = u - s.unit0, first = sh.first[si];
        const int un = u + gridDim.x;
        if (un < total) fill(item_of(un, si), b ^ 1);
        for (int r0 = 0; r0 < nt; r0 += 8) {
            run(red + w * PL);
            __syncthreads();
            if (r0 + 8 < nt) job(s, r0 + 8, blk);
            else if (un < total) job(sh.seg[b ^ 1], 0, un - sh.seg[b ^ 1].unit0);
            const int nr = min(8, nt - r0);
            for (int n = w; n < nr; n += GX_WARPS) {
                int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
                for (int k = 0; k < GX_WARPS; ++k) {
                    const int4 q = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                if constexpr (DOWN) gx_epi(s, blk, r0 + n, r0 + n, lane, v, y + size_t(p.members[first + r0 + n]) * ldy);
                else gx_epi(s, blk, r0 + n, s.tok_in[r0 + n], lane, v, nullptr);
            }
            __syncthreads();
        }
        if (un < total) si = item_of(un, si);
    }
}

template <class Dec> constexpr bool gx_ks = false;
template <> constexpr bool gx_ks<SyAvT3> = true;
constexpr int GX_KS_SLOTS = 1024;
constexpr int GX_KS_TILES = 4;
constexpr int GX_KS_MIN_KT = 64;

FQ_DEV int gx_ks_parts(const MoeSide& m, int total) {
    if (reinterpret_cast<const void*>(m.acc) == reinterpret_cast<const void*>(m.cnt) || total == 0 || m.kt < GX_KS_MIN_KT) return 1;
    const int room = min(int(gridDim.x), GX_KS_SLOTS);
    for (int S = 4; S > 1; S >>= 1)
        if (total * S <= room && m.kt >= S * GX_WARPS * GX_KS_TILES) return S;
    return 1;
}

FQ_DEV bool gx_ks_arrive(const MoeSide& m, int c, int S) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(m.cnt + c, 1u) == unsigned(S - 1);
        if (last) m.cnt[c] = 0;
    }
    __syncthreads();
    if (last) __threadfence();
    return last;
}

// Decode-size grouped MoE body (<= 16 rows): optional inline producer (BS > 0), self-plan, and KS split.
template <class Dec, bool DOWN, int BS = 0, bool XLATE = false, int NW = GX_WARPS, int FR = GF_ROWS, bool PIPE = false>
FQ_DEV void gx_body(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy, const GxFeed& f = {}) {
    static_assert(BS > 0 || !XLATE, "XLATE is the fed instances'");
    static_assert(NW == GX_WARPS || !DOWN, "wide: gate_up only");
    extern __shared__ int4 dec_sm[];
    __shared__ GxShared sh;
    constexpr bool FED = BS > 0;
    constexpr int PL = 8 * RSTR;
    int* red = reinterpret_cast<int*>(dec_sm);
    int8_t* fx = reinterpret_cast<int8_t*>(dec_sm) + gx_smem(NW);
    float* famax = reinterpret_cast<float*>(fx + FR * f.D);
    int* fsum = reinterpret_cast<int*>(famax + GF_ROWS);
    if constexpr (gx_nx<Dec> && !FED && NW == GX_WARPS) {
        if (DOWN || !p.picks) return gx_body_nx<Dec, DOWN>(p, m, y, ldy, sh, red);
    }
    const int units = m.n128 / 128;
    __shared__ int gmem[DOWN ? 1 : GX_PAIRS];
    const int* items = p.items;
    const int* members = p.members;
    int live;
    if (!DOWN && p.picks) {
        live = min(gx_plan(p, gmem, red, items), p.nitems);
        members = gmem;
    } else {
        live = min(p.counts[0], p.nitems);
    }
    const int total = gx_items(p, items, live, units, sh);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (!DOWN && blockIdx.x == 0) gx_pairs(p, items, live, members);
    if (FED && !DOWN && int(blockIdx.x) >= total) return;
    constexpr bool KS = !DOWN && !FED && NW == GX_WARPS && gx_ks<Dec>;
    int* ks = nullptr;
    if constexpr (KS) {
        __shared__ int ks_parts[2];
        ks = ks_parts;
    }
    int si = 0, fed = -1;
    bool made = false;
    auto item_of = [&](int u, int i) { while (u >= sh.end[i]) ++i; return i; };
    auto fill = [&](int i, int b) {
        const int e = sh.e[i], first = sh.first[i], cnt = sh.cnt[i];
        if (tid == 0) {
            moe_seg(sh.seg[b], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[b], DOWN ? first : 0, first, sh.end[i] - units);
            if (FED && cnt > 0) {
                sh.seg[b].xq = fx;
                sh.seg[b].ldx = f.D;
                sh.seg[b].xamax = famax;
                sh.seg[b].xsum = fsum;
            }
        }
        if (!DOWN && tid < cnt) sh.tok[b][tid] = members[first + tid] / p.slots;
    };
    int u = blockIdx.x, b = 0;
    if constexpr (KS) {
        const int S = gx_ks_parts(m, total), q = S > 1 ? u / total : 0;
        if (q >= S) return;
        u -= q * total;
        if (tid == 0) { ks[0] = S; ks[1] = total; }
        if (u < total) {
            si = item_of(u, si);
            fill(si, 0);
            if (S > 1 && tid == 0) {
                Seg& g = sh.seg[0];
                const int k0 = q * g.kt / S, k1 = (q + 1) * g.kt / S;
                g.w = reinterpret_cast<const uint4*>(g.w) + size_t(k0) * (Dec::WORDS / 4) * 32;
                g.xq += k0 * KSPAN;
                g.kts = k1 - k0;
            }
        }
    } else if (u < total) {
        si = item_of(u, si);
        fill(si, 0);
    }
    __syncthreads();
    for (; u < total; u += gridDim.x, b ^= 1) {
        const Seg& s = sh.seg[b];
        const int nt = s.ntok, blk = u - s.unit0, first = sh.first[si];
        for (int r0 = 0; r0 < nt; r0 += 8) {
            if constexpr (FED) {
                const bool need = r0 == 0 && (DOWN ? fed != si : !made);
                const uint32_t* sg = DOWN && f.isign ? f.isign + size_t(sh.e[si]) * f.sstride : f.isign;
                auto pre = [&] {
                    if (!need) return;
                    if constexpr (DOWN) {
                        for (int r = 0; r < nt; ++r) gf_row<BS, true, NW>(f.x + size_t(first + r) * f.ldx, f.D, sg, fx + r * f.D, famax + r, fsum + r);
                    } else {
                        for (int r = 0; r < f.rows; ++r) gf_row<BS, false, NW>(f.x + size_t(r) * f.ldx, f.D, sg, fx + r * f.D, famax + r, fsum + r);
                    }
                };
                gx_warp<Dec, true, decltype(pre), XLATE>(s, r0, nt, blk, w, s.kt, NW, lane, red + w * PL, pre);
                if (need) { fed = si; made = true; }
            } else {
                gx_warp<Dec, false, GxNoPre, false, PIPE>(s, r0, nt, blk, w, KS ? s.kts : s.kt, NW, lane, red + w * PL);
            }
            __syncthreads();
            const int un = u + gridDim.x;
            if (r0 + 8 >= nt && un < total) fill(item_of(un, si), b ^ 1);
            const int nr = min(8, nt - r0);
            if constexpr (KS) {
                if (ks[0] > 1) {
                    int4* slot = reinterpret_cast<int4*>(m.acc) + (r0 * 32 + lane);
                    for (int n = w; n < nr; n += NW) {
                        int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
                        for (int k = 0; k < NW; ++k) {
                            const int4 a = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                            v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
                        }
                        slot[int(blockIdx.x) * (GX_TILE * 32) + n * 32] = v;
                    }
                    if (!gx_ks_arrive(m, 2 * u + (r0 >> 3), ks[0])) continue;
                    for (int n = w; n < nr; n += NW)
#pragma unroll
                        for (int k = 0; k < NW; ++k)
                            *reinterpret_cast<int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n))) =
                                k < ks[0] ? __ldcg(slot + (k * ks[1] + u) * (GX_TILE * 32) + n * 32) : make_int4(0, 0, 0, 0);
                }
            }
            for (int n = w; n < nr; n += NW) {
                int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
                for (int k = 0; k < NW; ++k) {
                    const int4 q = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                if constexpr (DOWN) gx_epi(s, blk, r0 + n, r0 + n, lane, v, y + size_t(p.members[first + r0 + n]) * ldy);
                else gx_epi(s, blk, r0 + n, s.tok_in[r0 + n], lane, v, nullptr);
            }
            __syncthreads();
        }
        if (u + int(gridDim.x) < total) si = item_of(u + gridDim.x, si);
    }
}

// Verify calls (17+ rows, <= GX_VITEMS items): real items packed in plan order.
constexpr int GX_VITEMS = 1024;
struct GxVShared {
    unsigned item[GX_VITEMS];
    Seg seg[2];
    int first[2];
    int tok[2][TOKPAD];
};
FQ_DEV unsigned gx_pack(int e, int cnt, int first) {
    return unsigned(e) | (unsigned(cnt) << 11) | (unsigned(first) << 16);
}

FQ_DEV int gx_vitems(const MoePlan& p, int units, GxVShared& sh) {
    const int live = min(p.counts[0], p.nitems);
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(real ? 1 : 0, &tot);
        base += tot;
        if (real) sh.item[before] = gx_pack(e, cnt, first);
    }
    __syncthreads();
    return base * units;
}

FQ_DEV void gx_vpairs(const MoePlan& p) {
    const int live = min(p.counts[0], p.nitems), per = blockDim.x >> 4, c = gridDim.x - 1 - blockIdx.x;
    for (int i = c * per + (threadIdx.x >> 4); i < live; i += gridDim.x * per) {
        const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
        const bool real = e >= 0 && e < p.experts && cnt > 0;
        for (int j = threadIdx.x & 15; j < cnt; j += 16) {
            p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
            p.sidx[first + j] = real ? e : 0;
        }
    }
}

template <class Dec, bool DOWN>
FQ_DEV void gx_vbody_nx(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy, GxVShared& sh, int* red) {
    constexpr int PL = 8 * RSTR, W = Dec::WORDS, WCH = W / 4, KSTEP = GX_WARPS;
    static_assert(W <= 32, "two tiles in flight");
    const int units = m.n128 / 128;
    const int total = gx_vitems(p, units, sh);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    auto fill = [&](int u, int b) {
        const int k = u / units;
        const unsigned it = sh.item[k];
        const int e = int(it & 2047u), cnt = int((it >> 11) & 31u), first = int(it >> 16);
        if (tid == 0) {
            moe_seg(sh.seg[b], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[b], DOWN ? first : 0, first, k * units);
            sh.first[b] = first;
        }
        if (!DOWN && tid < cnt) sh.tok[b][tid] = p.members[first + tid] / p.slots;
    };
    uint32_t wd[2][W];
    uint4 bq[2];
    const uint4* base = nullptr;
    const int8_t* xp = nullptr;
    int kt1 = 0;
    auto job = [&](const Seg& s, int r0, int blk) {
        const int slot = r0 + g;
        xp = slot < s.ntok ? s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t : fq_zero_x + 16 * t;
        base = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * WCH * 32 + lane;
        kt1 = s.kt;
        if (w < kt1) {
            const uint4* q = base + size_t(w) * WCH * 32;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = ldg_stream16(q + c * 32);
                wd[0][4 * c] = v.x; wd[0][4 * c + 1] = v.y; wd[0][4 * c + 2] = v.z; wd[0][4 * c + 3] = v.w;
            }
            bq[0] = ldg_b16(xp + w * KSPAN);
        }
    };
    auto load = [&](int kt, uint32_t (&wr)[W], uint4& b) {
        const uint4* q = base + size_t(kt) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(q + c * 32);
            wr[4 * c] = v.x; wr[4 * c + 1] = v.y; wr[4 * c + 2] = v.z; wr[4 * c + 3] = v.w;
        }
        b = ldg_b16(xp + kt * KSPAN);
    };
    auto run = [&](int* rd) {
        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] = 0;
        auto compute = [&](const uint32_t (&wr)[W], const uint4& b) {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int j = 0; j < FJ; ++j) {
                    uint32_t a[4];
                    tile_regs<Dec>(wr, j, f, a);
                    mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        };
#pragma unroll 1
        for (int kt = w; kt < kt1; kt += 2 * KSTEP) {
            const int k2 = kt + KSTEP;
            if (k2 < kt1) load(k2, wd[1], bq[1]);
            compute(wd[0], bq[0]);
            if (k2 < kt1) {
                if (k2 + KSTEP < kt1) load(k2 + KSTEP, wd[0], bq[0]);
                compute(wd[1], bq[1]);
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 2 * t + c;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(rd + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                    make_int4(acc[2 * q][c], acc[2 * q][2 + c], acc[2 * q + 1][c], acc[2 * q + 1][2 + c]);
        }
    };
    int u = blockIdx.x, b = 0;
    if (u < total) fill(u, 0);
    __syncthreads();
    if (u < total) job(sh.seg[0], 0, u - sh.seg[0].unit0);
    for (; u < total; u += gridDim.x, b ^= 1) {
        const Seg& s = sh.seg[b];
        const int nt = s.ntok, blk = u - s.unit0, first = sh.first[b];
        const int un = u + gridDim.x;
        if (un < total) fill(un, b ^ 1);
        for (int r0 = 0; r0 < nt; r0 += 8) {
            run(red + w * PL);
            __syncthreads();
            if (r0 + 8 < nt) job(s, r0 + 8, blk);
            else if (un < total) job(sh.seg[b ^ 1], 0, un - sh.seg[b ^ 1].unit0);
            const int nr = min(8, nt - r0);
            for (int n = w; n < nr; n += GX_WARPS) {
                int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
                for (int k = 0; k < GX_WARPS; ++k) {
                    const int4 q = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                if constexpr (DOWN) gx_epi(s, blk, r0 + n, r0 + n, lane, v, y + size_t(p.members[first + r0 + n]) * ldy);
                else gx_epi(s, blk, r0 + n, s.tok_in[r0 + n], lane, v, nullptr);
            }
            __syncthreads();
        }
    }
    if (!DOWN) gx_vpairs(p);
}

template <class Dec, bool DOWN, int NW = GX_WARPS, bool PIPE = false>
FQ_DEV void gx_vbody(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy) {
    extern __shared__ int4 dec_sm[];
    __shared__ GxVShared sh;
    constexpr int PL = 8 * RSTR;
    int* red = reinterpret_cast<int*>(dec_sm);
    if constexpr (DOWN && gx_nx<Dec>) return gx_vbody_nx<Dec, DOWN>(p, m, y, ldy, sh, red);
    const int units = m.n128 / 128;
    const int total = gx_vitems(p, units, sh);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    auto fill = [&](int u, int b) {
        const int k = u / units;
        const unsigned it = sh.item[k];
        const int e = int(it & 2047u), cnt = int((it >> 11) & 31u), first = int(it >> 16);
        if (tid == 0) {
            moe_seg(sh.seg[b], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[b], DOWN ? first : 0, first, k * units);
            sh.first[b] = first;
        }
        if (!DOWN && tid < cnt) sh.tok[b][tid] = p.members[first + tid] / p.slots;
    };
    int u = blockIdx.x, b = 0;
    if (u < total) fill(u, 0);
    __syncthreads();
    for (; u < total; u += gridDim.x, b ^= 1) {
        const Seg& s = sh.seg[b];
        const int nt = s.ntok, blk = u - s.unit0, first = sh.first[b];
        for (int r0 = 0; r0 < nt; r0 += 8) {
            gx_warp<Dec, false, GxNoPre, false, PIPE>(s, r0, nt, blk, w, s.kt, NW, lane, red + w * PL);
            __syncthreads();
            const int un = u + gridDim.x;
            if (r0 + 8 >= nt && un < total) fill(un, b ^ 1);
            const int nr = min(8, nt - r0);
            for (int n = w; n < nr; n += NW) {
                int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
                for (int k = 0; k < NW; ++k) {
                    const int4 q = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                if constexpr (DOWN) gx_epi(s, blk, r0 + n, r0 + n, lane, v, y + size_t(p.members[first + r0 + n]) * ldy);
                else gx_epi(s, blk, r0 + n, s.tok_in[r0 + n], lane, v, nullptr);
            }
            __syncthreads();
        }
    }
    if (!DOWN) gx_vpairs(p);
}

}  // namespace tf_fitq
