// FITQ prompt path: CTA = 128 rows x 128 tokens over K in 256-column chunks; epi_a8 makes prompt rows = decode rows.
#pragma once
#include "fitq_gemv.cuh"

namespace tf_fitq {

FQ_DEV void cp_async16(void* sdst, const void* gsrc, int bytes) { tf_common::cp16z(sdst, gsrc, bytes != 0); }
FQ_DEV void cp_async_commit() { tf_common::cp_commit(); }
FQ_DEV void cp_async_wait0() { tf_common::cp_wait<0>(); }

// NW warps a CTA: 128 matrix rows x 16 NW token rows over K in 32 NW-column chunks (8: 128 tokens, 256 columns; 4: an
template <int NW, bool SWIZ = false> struct PreCfgT {
    static constexpr int CK = 32 * NW;              // columns a chunk
    static constexpr int TOK = 16 * NW;             // token rows a CTA
    static constexpr int BROW = SWIZ ? CK : CK + 64;
    static constexpr int KC = CK / 32;              // IMMA k-steps a chunk
    static constexpr int A_BYTES = 128 * CK, B_BYTES = TOK * BROW;
    static constexpr int SMEM = 2 * A_BYTES + 2 * B_BYTES > TOK * 132 * 4 ? 2 * A_BYTES + 2 * B_BYTES : TOK * 132 * 4;
};
using PreCfg = PreCfgT<8>;
using PreCfg4 = PreCfgT<4, true>;

// warp w loads 64-column tile w >> 1 of the chunk and decodes its fragments 8 (w & 1) .. + 7 (j = q >> 1, f = q & 1)
template <class Dec> FQ_DEV void pre_load(const Seg& s, int blk, int kp, int cw, int w, int lane, uint32_t (&wd)[Dec::WORDS]) {
    constexpr int WCH = Dec::WORDS / 4;
    if (w >= cw / 32) return;
    const size_t tile = size_t(blk) * s.kt + kp / KSPAN + (w >> 1);
    const uint4* p = reinterpret_cast<const uint4*>(s.w) + tile * WCH * 32 + lane;
#pragma unroll
    for (int c = 0; c < WCH; ++c) {
        const uint4 v = ldg_stream16(p + c * 32);
        wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
    }
}
template <class Dec, int KC, int Q0> FQ_DEV void pre_decode_q(int tc, int lane, const uint32_t (&wd)[Dec::WORDS], uint4* sA) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int j = (Q0 + q) >> 1, f = (Q0 + q) & 1;
        uint32_t a[4];
        tile_regs<Dec>(wd, j, f, a);
        sA[(j * KC + 2 * tc + f) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    }
}
template <class Dec, int KC = PreCfg::KC> FQ_DEV void pre_decode(int cw, int w, int lane, const uint32_t (&wd)[Dec::WORDS], uint4* sA) {
    if (w >= cw / 32) return;
    if (w & 1) pre_decode_q<Dec, KC, 8>(w >> 1, lane, wd, sA);
    else pre_decode_q<Dec, KC, 0>(w >> 1, lane, wd, sA);
}

// Per-segment prompt tile body (blk, token range [tb0, tb0 + nth)); 32*NW threads, shared PreCfgT<NW, SWIZ>::SMEM.
template <class Dec, int VAR, int NW = 8, bool SWIZ = false, bool PREFETCH_W = true>
FQ_DEV void gpre_seg(const Seg& s, int blk, int tb0, int nth) {
    using P = PreCfgT<NW, SWIZ>;
    constexpr int CPR = P::CK / 16, M8 = P::TOK / 16;   // B staging: 16-byte copies a token row; rows a thread
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;   // IMMA warp tile: mma row tiles 4 wr .. 4 wr + 3, tokens 32 wc .. + 31
    const int Kw = s.kt * KSPAN, nch = (Kw + P::CK - 1) / P::CK;
    const bool wact = 32 * wc < nth;
    auto sA = [&](int c) { return reinterpret_cast<uint4*>(sbase + (c & 1) * P::A_BYTES); };
    auto sB = [&](int c) { return sbase + 2 * P::A_BYTES + (c & 1) * P::B_BYTES; };
    auto cw_of = [&](int c) { return min(P::CK, Kw - P::CK * c); };
    // the epilogue's per-token inputs, loaded now (each token's were global-load chains inside the epilogue's loop):
    const int row0 = blk * 128 + 4 * lane;
    float tcx = 0.0f, tmg = 0.0f;
    uint2 sv = make_uint2(0u, 0u);
    uint32_t sb = 0;
    if constexpr (VAR == V_FULL) {
        const int tok = 16 * w + lane;
        if (lane < 16 && tok < nth) {
            const int xr = s.tok_in ? s.tok_in[tb0 + tok] : tb0 + tok;
            tcx = fmul(s.c, i2f(s.xsum[xr]));
            tmg = fmul(s.xamax[xr], s.g);
        }
        sv = epi_scales(s, row0);
        sb = epi_signs(s, row0);
    }
    uint32_t wd[Dec::WORDS];
    // B staging: thread (r0 = tid / CPR, c16) copies 16-byte segment c16 of token rows r0 + 16 m (m < M8) every chunk
    const int r0 = threadIdx.x / CPR, c16 = threadIdx.x % CPR;
    const uint8_t* gsrc[M8];
    unsigned rv = 0;
#pragma unroll
    for (int m = 0; m < M8; ++m) {
        const int row = r0 + 16 * m;
        const int xr = row < nth ? (s.tok_in ? s.tok_in[tb0 + row] : tb0 + row) : 0;
        gsrc[m] = reinterpret_cast<const uint8_t*>(s.xq) + size_t(xr) * s.ldx + 16 * c16;
        rv |= (row < nth ? 1u : 0u) << m;
    }
    auto swiz = [](int r, int c) { return SWIZ ? (c ^ ((r & 1) << 2)) : c; };
    auto stage_b = [&](int c) {
        const bool cv = 16 * c16 < cw_of(c);
        uint8_t* b = sB(c);
#pragma unroll
        for (int m = 0; m < M8; ++m) {
            const int r = r0 + 16 * m;
            cp_async16(b + r * P::BROW + 16 * swiz(r, c16), gsrc[m] + (cv ? P::CK * c : 0), (cv && ((rv >> m) & 1u)) ? 16 : 0);
        }
        cp_async_commit();
    };
    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
    pre_load<Dec>(s, blk, 0, cw_of(0), w, lane, wd);
    stage_b(0);
    pre_decode<Dec, P::KC>(cw_of(0), w, lane, wd, sA(0));
    if constexpr (PREFETCH_W) if (nch > 1) pre_load<Dec>(s, blk, P::CK, cw_of(1), w, lane, wd);
#pragma unroll 1
    for (int c = 0; c < nch; ++c) {
        cp_async_wait0();
        __syncthreads();                      // stage c complete (A decoded, B landed); stage c + 1 free
        if (c + 1 < nch) stage_b(c + 1);
        if (wact) {
            const uint4* a4 = sA(c) + (4 * wr) * P::KC * 32 + lane;
            const int nk2 = cw_of(c) >> 6;
#pragma unroll 1
            for (int k2 = 0; k2 < nk2; ++k2) {
                uint4 bb[4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int r = 32 * wc + 8 * n + g;
                    bb[n] = *reinterpret_cast<const uint4*>(sB(c) + r * P::BROW + 16 * swiz(r, 4 * k2 + t));
                }
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint4 av = a4[(i * P::KC + 2 * k2 + f) * 32];
                        const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                        for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                    }
            }
        }
        if (c + 1 < nch) {
            if constexpr (!PREFETCH_W) pre_load<Dec>(s, blk, P::CK * (c + 1), cw_of(c + 1), w, lane, wd);
            pre_decode<Dec, P::KC>(cw_of(c + 1), w, lane, wd, sA(c + 1)); // its last readers finished before this bar
            if constexpr (PREFETCH_W) if (c + 2 < nch) pre_load<Dec>(s, blk, P::CK * (c + 2), cw_of(c + 2), w, lane, wd);
        }
    }
    __syncthreads();
    int* sI = reinterpret_cast<int*>(smem);   // the int32 sums by matrix row: [TOK tokens][132]
    if (wact) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int R = mrow(4 * wr + i, g, r >> 1), tok = 32 * wc + 8 * n + 2 * t + (r & 1);
                    if (tok < nth) sI[tok * 132 + R] = acc[i][n][r];
                }
    }
    __syncthreads();
    for (int tt = 0; tt < 16; ++tt) {
        const int tok = 16 * w + tt;
        if (tok >= nth) break;   // (warp-uniform; tokens dense from 0)
        const int4 v = *reinterpret_cast<const int4*>(sI + tok * 132 + 4 * lane);
        if constexpr (VAR == V_ACC) {
            *reinterpret_cast<int4*>(s.acc + size_t(tb0 + tok) * s.n128 + blk * 128 + 4 * lane) = v;
        } else {
            epi_a8_rows_sb(s, tb0 + tok, row0, sv, sb, __shfl_sync(0xffffffffu, tcx, tt), __shfl_sync(0xffffffffu, tmg, tt), lane, v);
        }
    }
}

// CTA = (segs[k].b0 + 128-row block) ntb + token block, ntb = ceil(rows / TOK); 32 NW threads, shared P::SMEM.
template <class Dec, int VAR, int NW = 8, bool SWIZ = false>
FQ_DEV void gpre_body(const Seg* __restrict__ segs, int nseg, int rows) {
    using P = PreCfgT<NW, SWIZ>;
    if (nseg <= 0 || rows < 0) return;
    const int ntb = rows > 0 ? (rows + P::TOK - 1) / P::TOK : 1, gb = int(blockIdx.x) / ntb, tb = int(blockIdx.x) % ntb;
    if (gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    int lo = 0, hi = nseg - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (segs[mid].b0 <= gb) lo = mid; else hi = mid - 1; }
    const Seg s = segs[lo];
    const int tb0 = tb * P::TOK, nth = min(P::TOK, (rows > 0 ? rows : s.ntok) - tb0);
    if (nth <= 0) return;
    gpre_seg<Dec, VAR, NW, SWIZ>(s, gb - s.b0, tb0, nth);
}

// ---- prompt rows with the weights decoded once a launch (gpre_body's bits): predec_body decodes every (128-row bloc
struct PreOnce {
    static constexpr int CK = 128, KC = CK / 32, BROW = CK + 64, TT = 256;
    static constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    static constexpr int SMEM = 2 * STAGE > TT * 132 * 4 ? 2 * STAGE : TT * 132 * 4;
};

FQ_DEV int seg_at(const Seg* __restrict__ segs, int nseg, int gb) {
    int lo = 0, hi = nseg - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (segs[mid].b0 <= gb) lo = mid; else hi = mid - 1; }
    return lo;
}

// CTA = 128-row block gb x 256-column chunk c (grid blocks x nch2 / 2); 256 threads, no shared memory
template <class Dec>
FQ_DEV void predec_body(const Seg* __restrict__ segs, int nseg, uint4* __restrict__ tab, int nch2) {
    using P = PreCfg;
    const int nm = nch2 >> 1, gb = int(blockIdx.x) / nm, c = int(blockIdx.x) % nm;
    if (nseg <= 0 || gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    const Seg s = segs[seg_at(segs, nseg, gb)];
    const int Kw = s.kt * KSPAN, nch = (Kw + P::CK - 1) / P::CK;
    if (c >= nch) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, cw = min(P::CK, Kw - P::CK * c);
    if (w >= cw / 32) return;
    uint32_t wd[Dec::WORDS];
    pre_load<Dec>(s, gb - s.b0, P::CK * c, cw, w, lane, wd);
    const int tile = 4 * c + (w >> 1);   // 64-column tile: half tile % 2 of 128-column chunk tile / 2
    uint4* dst = tab + (size_t(gb) * nch2 + tile / 2) * (PreOnce::A_BYTES / 16);
    if (w & 1) pre_decode_q<Dec, PreOnce::KC, 8>(tile % 2, lane, wd, dst);
    else pre_decode_q<Dec, PreOnce::KC, 0>(tile % 2, lane, wd, dst);
}

// CTA = (segs[k].b0 + 128-row block) ntb + token block, ntb = ceil(rows / 256); 256 threads, shared PreOnce::SMEM
template <class Dec, int VAR>
FQ_DEV void gpre_once_body(const Seg* __restrict__ segs, int nseg, int rows, const uint4* __restrict__ tab, int nch2) {
    using P = PreOnce;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;   // IMMA warp tile: mma row tiles 4 wr .. 4 wr + 3, tokens 64 wc .. + 63
    if (nseg <= 0 || rows <= 0) return;
    const int ntb = (rows + P::TT - 1) / P::TT, gb = int(blockIdx.x) / ntb, tb = int(blockIdx.x) % ntb;
    if (gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    const Seg s = segs[seg_at(segs, nseg, gb)];
    const int blk = gb - s.b0;
    const int tb0 = tb * P::TT, nth = min(P::TT, rows - tb0);
    // the epilogue's per-token inputs, loaded now: lane l of warp w holds token 32 w + l's c xsum and xamax g
    float tcx = 0.0f, tmg = 0.0f;
    const int row0 = blk * 128 + 4 * lane;
    uint2 sv = make_uint2(0u, 0u);
    if constexpr (VAR == V_FULL) {
        if (32 * w + lane < nth) {
            const int tok = 32 * w + lane, xr = s.tok_in ? s.tok_in[tb0 + tok] : tb0 + tok;
            tcx = fmul(s.c, i2f(s.xsum[xr]));
            tmg = fmul(s.xamax[xr], s.g);
        }
        sv = epi_scales(s, row0);
    }
    const int Kw = s.kt * KSPAN, nch = (Kw + P::CK - 1) / P::CK;
    const bool wact = 64 * wc < nth;
    auto sA = [&](int c) { return reinterpret_cast<uint4*>(sbase + (c & 1) * P::STAGE); };
    auto sB = [&](int c) { return sbase + (c & 1) * P::STAGE + P::A_BYTES; };
    auto cw_of = [&](int c) { return min(P::CK, Kw - P::CK * c); };
    const uint4* atab = tab + size_t(gb) * nch2 * (P::A_BYTES / 16);
    // B staging: thread (r0 = tid / 8, c16 = tid % 8) copies 16-byte segment c16 of token rows r0 + 32 m (m < 8)
    const int r0 = threadIdx.x >> 3, c16 = threadIdx.x & 7;
    const uint8_t* gsrc[8];
    unsigned rv = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int row = r0 + 32 * m;
        const int xr = row < nth ? (s.tok_in ? s.tok_in[tb0 + row] : tb0 + row) : 0;
        gsrc[m] = reinterpret_cast<const uint8_t*>(s.xq) + size_t(xr) * s.ldx + 16 * c16;
        rv |= (row < nth ? 1u : 0u) << m;
    }
    auto stage = [&](int c) {
        const uint4* a = atab + size_t(c) * (P::A_BYTES / 16);
        uint4* d = sA(c);
#pragma unroll
        for (int m = 0; m < P::A_BYTES / 16 / 256; ++m) cp_async16(d + threadIdx.x + 256 * m, a + threadIdx.x + 256 * m, 16);
        const bool cv = 16 * c16 < cw_of(c);
        uint8_t* b = sB(c) + r0 * P::BROW + 16 * c16;
#pragma unroll
        for (int m = 0; m < 8; ++m)
            cp_async16(b + 32 * m * P::BROW, gsrc[m] + (cv ? P::CK * c : 0), (cv && ((rv >> m) & 1u)) ? 16 : 0);
        cp_async_commit();
    };
    int acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
    stage(0);
#pragma unroll 1
    for (int c = 0; c < nch; ++c) {
        cp_async_wait0();
        __syncthreads();                      // stage c landed; stage c + 1 free
        if (c + 1 < nch) stage(c + 1);
        if (wact) {
            const uint4* a4 = sA(c) + (4 * wr) * P::KC * 32 + lane;
            const uint8_t* b0 = sB(c) + (64 * wc + g) * P::BROW + 16 * t;
            const int nk2 = cw_of(c) >> 6;
#pragma unroll 1
            for (int k2 = 0; k2 < nk2; ++k2) {
                uint4 bb[8];
#pragma unroll
                for (int n = 0; n < 8; ++n) bb[n] = *reinterpret_cast<const uint4*>(b0 + 8 * n * P::BROW + 64 * k2);
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint4 av = a4[(i * P::KC + 2 * k2 + f) * 32];
                        const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                        for (int n = 0; n < 8; ++n) mma_u8(acc[i][n], a, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                    }
            }
        }
    }
    __syncthreads();
    int* sI = reinterpret_cast<int*>(smem);   // the int32 sums by matrix row: [256 tokens][132]
    if (wact) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int R = mrow(4 * wr + i, g, r >> 1), tok = 64 * wc + 8 * n + 2 * t + (r & 1);
                    if (tok < nth) sI[tok * 132 + R] = acc[i][n][r];
                }
    }
    __syncthreads();
    // the A8 epilogue: warp w's tokens 32 w .. 32 w + 31 (dense from 0, so the first past nth ends the warp's)
#pragma unroll 4
    for (int tt = 0; tt < 32; ++tt) {
        const int tok = 32 * w + tt;
        if (tok >= nth) break;
        const int4 v = *reinterpret_cast<const int4*>(sI + tok * 132 + 4 * lane);
        if constexpr (VAR == V_ACC) {
            *reinterpret_cast<int4*>(s.acc + size_t(tb0 + tok) * s.n128 + blk * 128 + 4 * lane) = v;
        } else {
            epi_a8_rows(s, tb0 + tok, row0, sv, __shfl_sync(0xffffffffu, tcx, tt), __shfl_sync(0xffffffffu, tmg, tt), lane, v);
        }
    }
}

// ---- routed-expert items of <= 256 tokens (fitq_moe.cu's table at tile 256; gpre_body's bits): gpre_body's in-CTA d
struct PreItem {
    static constexpr int TT = 256, BCK = 128, BROW = BCK + 64;
    static constexpr int A_BYTES = PreCfg::A_BYTES, B_BYTES = TT * BROW, OFF = 2 * A_BYTES + 2 * B_BYTES;
    static constexpr int SMEM = OFF + TT * 4 > TT * 132 * 4 ? OFF + TT * 4 : TT * 132 * 4;
};

// Per-segment 256-token item body (blk, nth <= 256); 256 threads, shared PreItem::SMEM.
template <class Dec>
FQ_DEV void gpre_item_seg(const Seg& s, int blk, int nth) {
    using P = PreItem;
    constexpr int KC = PreCfg::KC;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;   // IMMA warp tile: mma row tiles 4 wr .. 4 wr + 3, tokens 64 wc .. + 63
    // token threadIdx.x's input row offset; lane l of warp w holds token 32 w + l's c xsum and xamax g (the epilogue'
    uint32_t* sOff = reinterpret_cast<uint32_t*>(sbase + P::OFF);
    float tcx = 0.0f, tmg = 0.0f;
    {
        const int tok = int(threadIdx.x), xr = tok < nth ? (s.tok_in ? s.tok_in[tok] : tok) : 0;
        sOff[tok] = uint32_t(xr) * uint32_t(s.ldx);
        if (tok < nth) {
            tcx = fmul(s.c, i2f(s.xsum[xr]));
            tmg = fmul(s.xamax[xr], s.g);
        }
    }
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const int Kw = s.kt * KSPAN, nch = (Kw + PreCfg::CK - 1) / PreCfg::CK, nh = (Kw + P::BCK - 1) / P::BCK;
    const bool wact = 64 * wc < nth;
    auto sA = [&](int c) { return reinterpret_cast<uint4*>(sbase + (c & 1) * P::A_BYTES); };
    auto sB = [&](int h) { return sbase + 2 * P::A_BYTES + (h & 1) * P::B_BYTES; };
    auto cwa = [&](int c) { return min(PreCfg::CK, Kw - PreCfg::CK * c); };
    auto cwb = [&](int h) { return min(P::BCK, Kw - P::BCK * h); };
    // B staging: thread (r0 = tid / 8, c16 = tid % 8) copies 16-byte segment c16 of token rows r0 + 32 m (m < 8)
    const int r0 = threadIdx.x >> 3, c16 = threadIdx.x & 7;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(s.xq) + 16 * c16;
    auto stage_b = [&](int h) {
        const bool cv = 16 * c16 < cwb(h);
        uint8_t* b = sB(h) + r0 * P::BROW + 16 * c16;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int row = r0 + 32 * m;
            cp_async16(b + 32 * m * P::BROW, xb + sOff[row] + (cv ? P::BCK * h : 0), (cv && row < nth) ? 16 : 0);
        }
        cp_async_commit();
    };
    uint32_t wd[Dec::WORDS];
    int acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
    pre_load<Dec>(s, blk, 0, cwa(0), w, lane, wd);
    __syncthreads();                          // sOff written
    stage_b(0);
    pre_decode<Dec>(cwa(0), w, lane, wd, sA(0));
    if (nch > 1) pre_load<Dec>(s, blk, PreCfg::CK, cwa(1), w, lane, wd);
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        const int c = h >> 1;
        cp_async_wait0();
        __syncthreads();                      // half h landed, chunk c decoded; B stage h + 1 free
        if (h + 1 < nh) stage_b(h + 1);
        if (wact) {
            const uint4* a4 = sA(c) + (4 * wr) * KC * 32 + 4 * (h & 1) * 32 + lane;
            const uint8_t* b0 = sB(h) + (64 * wc + g) * P::BROW + 16 * t;
            const int nk2 = cwb(h) >> 6;
#pragma unroll 1
            for (int k2 = 0; k2 < nk2; ++k2) {
                uint4 bb[8];
#pragma unroll
                for (int n = 0; n < 8; ++n) bb[n] = *reinterpret_cast<const uint4*>(b0 + 8 * n * P::BROW + 64 * k2);
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint4 av = a4[(i * KC + 2 * k2 + f) * 32];
                        const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                        for (int n = 0; n < 8; ++n) mma_u8(acc[i][n], a, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                    }
            }
        }
        // chunk c's last half done: decode chunk c + 1 (its stage's last readers, chunk c - 1, ended before this barr
        if (((h & 1) || h + 1 == nh) && c + 1 < nch) {
            pre_decode<Dec>(cwa(c + 1), w, lane, wd, sA(c + 1));
            if (c + 2 < nch) pre_load<Dec>(s, blk, PreCfg::CK * (c + 2), cwa(c + 2), w, lane, wd);
        }
    }
    __syncthreads();
    int* sI = reinterpret_cast<int*>(smem);   // the int32 sums by matrix row: [256 tokens][132]
    if (wact) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int R = mrow(4 * wr + i, g, r >> 1), tok = 64 * wc + 8 * n + 2 * t + (r & 1);
                    if (tok < nth) sI[tok * 132 + R] = acc[i][n][r];
                }
    }
    __syncthreads();
    // the A8 epilogue: warp w's tokens 32 w .. 32 w + 31 (dense from 0, so the first past nth ends the warp's)
#pragma unroll 4
    for (int tt = 0; tt < 32; ++tt) {
        const int tok = 32 * w + tt;
        if (tok >= nth) break;
        const int4 v = *reinterpret_cast<const int4*>(sI + tok * 132 + 4 * lane);
        epi_a8_rows(s, tok, row0, sv, __shfl_sync(0xffffffffu, tcx, tt), __shfl_sync(0xffffffffu, tmg, tt), lane, v);
    }
}

// CTA = segs[k].b0 + 128-row block; each segment's own s.ntok (<= 256) token rows; 256 threads, shared PreItem::SMEM
template <class Dec>
FQ_DEV void gpre_item_body(const Seg* __restrict__ segs, int nseg) {
    if (nseg <= 0) return;
    const int gb = int(blockIdx.x);
    if (gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    const Seg s = segs[seg_at(segs, nseg, gb)];
    const int nth = min(PreItem::TT, s.ntok);
    if (nth <= 0) return;
    gpre_item_seg<Dec>(s, gb - s.b0, nth);
}

// Compact 48.5 KiB 128-row prompt tile: 4 warps (128 threads), occ=2 on sm_80 AND 99 KiB sm_86/89/120 GPUs.
struct PreCfg8s {
    static constexpr int CK = 128, TOK = 128, BCK = 64, BROW = 64, KC = 4;
    static constexpr int A_BYTES = 128 * CK, B_BYTES = TOK * BROW, OFF = 2 * A_BYTES + 2 * B_BYTES;
    static constexpr int SMEM = OFF + TOK * 4;
};

template <class Dec, int VAR, bool PREFETCH_W = (Dec::WORDS < 64)>
FQ_DEV void gpre8_seg(const Seg& s, int blk, int tb0, int nth) {
    using P = PreCfg8s;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;   // IMMA warp tile: 64 matrix rows (4 tiles) x 64 tokens (8 tiles)
    const int Kw = s.kt * KSPAN, nch = (Kw + P::CK - 1) / P::CK, nh = s.kt;
    const bool wact = 64 * wc < nth;
    auto sA = [&](int c) { return reinterpret_cast<uint4*>(sbase + (c & 1) * P::A_BYTES); };
    auto sB = [&](int h) { return sbase + 2 * P::A_BYTES + (h & 1) * P::B_BYTES; };
    auto cwa = [&](int c) { return min(P::CK, Kw - P::CK * c); };
    uint32_t* sOff = reinterpret_cast<uint32_t*>(sbase + P::OFF);
    const int row0 = blk * 128 + 4 * lane;
    float tcx = 0.0f, tmg = 0.0f;
    uint2 sv = make_uint2(0u, 0u);
    uint32_t sb = 0;
    {
        const int tok = int(threadIdx.x), xr = tok < nth ? (s.tok_in ? s.tok_in[tb0 + tok] : tb0 + tok) : 0;
        sOff[tok] = uint32_t(xr) * uint32_t(s.ldx);
        if constexpr (VAR == V_FULL) {
            if (tok < nth) {
                tcx = fmul(s.c, i2f(s.xsum[xr]));
                tmg = fmul(s.xamax[xr], s.g);
            }
            sv = epi_scales(s, row0);
            sb = epi_signs(s, row0);
        }
    }
    const int r0 = threadIdx.x >> 2, c16 = threadIdx.x & 3;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(s.xq) + 16 * c16;
    auto stage_b = [&](int h) {
        uint8_t* b = sB(h) + r0 * P::BROW + 16 * c16;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int row = r0 + 32 * m;
            cp_async16(b + 32 * m * P::BROW, xb + sOff[row] + P::BCK * h, (row < nth) ? 16 : 0);
        }
        cp_async_commit();
    };
    uint32_t wd[Dec::WORDS];
    int acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
    pre_load<Dec>(s, blk, 0, cwa(0), w, lane, wd);
    __syncthreads();                          // sOff written
    stage_b(0);
    pre_decode<Dec, P::KC>(cwa(0), w, lane, wd, sA(0));
    if constexpr (PREFETCH_W) if (nch > 1) pre_load<Dec>(s, blk, P::CK, cwa(1), w, lane, wd);
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        const int c = h >> 1;
        cp_async_wait0();
        __syncthreads();
        if (h + 1 < nh) stage_b(h + 1);
        if (wact) {
            const uint4* a4 = sA(c) + ((4 * wr) * P::KC + 2 * (h & 1)) * 32 + lane;
            const uint8_t* b0 = sB(h) + (64 * wc + g) * P::BROW + 16 * t;
            uint4 bb[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) bb[n] = *reinterpret_cast<const uint4*>(b0 + 8 * n * P::BROW);
#pragma unroll
            for (int f = 0; f < 2; ++f) for (int i = 0; i < 4; ++i) {
                const uint4 av = a4[(i * P::KC + f) * 32];
                const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                for (int n = 0; n < 8; ++n) mma_u8(acc[i][n], a, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
            }
        }
        if (((h & 1) || h + 1 == nh) && c + 1 < nch) {
            if constexpr (!PREFETCH_W) pre_load<Dec>(s, blk, P::CK * (c + 1), cwa(c + 1), w, lane, wd);
            pre_decode<Dec, P::KC>(cwa(c + 1), w, lane, wd, sA(c + 1));
            if constexpr (PREFETCH_W) if (c + 2 < nch) pre_load<Dec>(s, blk, P::CK * (c + 2), cwa(c + 2), w, lane, wd);
        }
    }
    __syncthreads();
    int* sI = reinterpret_cast<int*>(smem);   // [64 tokens][132] = 33 KiB, drained in two 64-token halves
    for (int half = 0; half < 2; ++half) {
        const int base_tok = 64 * half;
        if (base_tok >= nth) break;
        if (wc == half && wact) {
#pragma unroll
            for (int i = 0; i < 4; ++i) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) {
                const int R = mrow(4 * wr + i, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
                if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
            }
        }
        __syncthreads();
        if (wc == half) {
#pragma unroll 4
            for (int tt = 0; tt < 32; ++tt) {
                const int tok = 32 * w + tt;
                if (tok >= nth) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + (tok - base_tok) * 132 + 4 * lane);
                if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(s.acc + size_t(tb0 + tok) * s.n128 + blk * 128 + 4 * lane) = v;
                else epi_a8_rows_sb(s, tb0 + tok, row0, sv, sb, __shfl_sync(0xffffffffu, tcx, tt), __shfl_sync(0xffffffffu, tmg, tt), lane, v);
            }
        }
        if (half == 0) __syncthreads();
    }
}

template <class Dec, int VAR>
FQ_DEV void gpre8_body(const Seg* __restrict__ segs, int nseg, int rows) {
    if (nseg <= 0 || rows < 0) return;
    const int ntb = rows > 0 ? (rows + PreCfg8s::TOK - 1) / PreCfg8s::TOK : 1;
    const int gb = int(blockIdx.x) / ntb, tb = int(blockIdx.x) % ntb;
    if (gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    const Seg s = segs[seg_at(segs, nseg, gb)];
    const int tb0 = tb * PreCfg8s::TOK, nth = min(PreCfg8s::TOK, (rows > 0 ? rows : s.ntok) - tb0);
    if (nth <= 0) return;
    gpre8_seg<Dec, VAR>(s, gb - s.b0, tb0, nth);
}

}  // namespace tf_fitq
