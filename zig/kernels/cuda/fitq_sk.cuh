// FITQ 65-128-row decode as stream-K shares (tf_fitq_dec_<code>_16k): equal k-tile shares a CTA, int32 sums
#pragma once
#include "fitq_gemv.cuh"

namespace tf_fitq {

// An item's tiles [a, b): dec_cta's 32-row body; boundary items red_add partials, the last arriver merges
template <class Dec, int VAR>
FQ_DEV void dec_sk_cta(const Seg& s, int nt, int blk, int p, int a, int b, int* red, unsigned* flag) {
    constexpr int PL = 8 * 4 * RSTR;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (nt > 24) dec_warp<Dec, VAR, 4, 4>(s, nt, blk, a + w, b, 4, lane, red + w * PL, {}, 32 * p);
    else dec_warp<Dec, VAR, 3, 4>(s, nt, blk, a + w, b, 4, lane, red + w * PL, {}, 32 * p);
    __syncthreads();
    constexpr int RW = (8 * 4 + 3) / 4;   // token rows a warp at most
    const int row0 = blk * 128 + 4 * lane;
    const bool direct = a == 0 && b == s.kt;
    EpiIn ei;
    if (VAR == V_FULL && direct) epi_in<4>(ei, s, row0, w, nt, lane, 32 * p);
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int n = w + i * 4;
        if (n >= nt) break;
        int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int4 q = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
            v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
        }
        int* pa = s.acc + size_t(32 * p + n) * s.n128 + row0;
        if (direct) {
            if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(pa) = v;
            else epi_a8_rows_sb(s, 32 * p + n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
        } else {
            red_add(pa, v.x); red_add(pa + 1, v.y); red_add(pa + 2, v.z); red_add(pa + 3, v.w);
        }
    }
    if (VAR == V_FULL && !direct) {
        __syncthreads();
        if (tid == 0) {
            const unsigned add = unsigned(b - a);
            *flag = (arrive_acq_rel(s.cnt + blk + p * (s.n128 >> 7), add) + add == unsigned(s.kt)) ? 1u : 0u;
        }
        __syncthreads();
        if (*flag) {
            epi_in<4>(ei, s, row0, w, nt, lane, 32 * p);
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                const int n = w + i * 4;
                if (n >= nt) break;
                int* pa = s.acc + size_t(32 * p + n) * s.n128 + row0;
                const int4 v = ld_cg4(pa);
                st_cg4(pa, make_int4(0, 0, 0, 0));
                epi_a8_rows_sb(s, 32 * p + n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
            }
            if (tid == 0) s.cnt[blk + p * (s.n128 >> 7)] = 0;
        }
    }
    __syncthreads();   // red and flag are reused by the CTA's next item
}

// Items in (block, part, k-tile) order; CTAs take equal contiguous tile shares (the first tot % ctas one more)
template <class Dec, int VAR, class Segs>
FQ_DEV void gdec_sk_body(const Segs& segs, int nseg, int rows) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + 4 * 8 * 4 * RSTR);
    if (nseg <= 0 || rows <= 0) return;
    const int parts = rows <= 32 ? 1 : rows <= 64 ? 2 : rows <= 96 ? 3 : 4;   // ceil(rows / 32): no empty part
    int tot = 0;   // the launch's k-tiles: blocks x parts x kt a segment
    for (int i = 0; i < nseg; ++i) tot += (segs[i].n128 >> 7) * parts * segs[i].kt;
    if (tot <= 0) return;
    const int ctas = int(gridDim.x);
    const int per0 = tot / ctas, rem = tot % ctas;
    const int me = int(blockIdx.x);
    const int t0 = me * per0 + (me < rem ? me : rem);
    const int t1 = t0 + per0 + (me < rem ? 1 : 0);
    if (t0 >= tot) return;
    int si = 0, base = 0;   // base: the launch's tiles before segment si
    while (si + 1 < nseg && t0 >= base + (segs[si].n128 >> 7) * parts * segs[si].kt) {
        base += (segs[si].n128 >> 7) * parts * segs[si].kt;
        ++si;
    }
    int t = t0;
    while (t < t1) {
        const Seg& s = segs[si];
        const int nb = s.n128 >> 7, kt = s.kt;
        const int seg_end = base + nb * parts * kt;
        const int end = t1 < seg_end ? t1 : seg_end;
        while (t < end) {   // t global; item, it0, a, b local to the segment
            const int lt = t - base;
            const int item = lt / kt, it0 = item * kt;
            const int a = lt - it0, b = kt < end - base - it0 ? kt : end - base - it0;
            const int blk = item / parts, p = item - parts * blk;
            const int nt0 = rows - 32 * p;
            dec_sk_cta<Dec, VAR>(s, nt0 < 32 ? nt0 : 32, blk, p, a, b, red, flag);
            t = base + it0 + b;
        }
        base = seg_end;
        ++si;
    }
}

// Small-row (1..16 rows) Stream-K CTA: eliminates SM wave imbalance on 74-SM GPUs; 4-k-tile aligned splits.
template <class Dec, int VAR, int NT, int NTX, bool PIPE2, class V = NoVs>
FQ_DEV void dec_sk_small_cta(const Seg& s, int nt, int blk, int a, int b, int* red, unsigned* flag, V vs = {}) {
    constexpr int PL = 8 * NTX * RSTR;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    dec_warp<Dec, VAR, NT, NTX, PIPE2>(s, nt, blk, a + w, b, 4, lane, red + w * PL, vs, 0);
    __syncthreads();
    constexpr int RW = (8 * NTX + 3) / 4;
    const int row0 = blk * 128 + 4 * lane;
    const bool direct = a == 0 && b == s.kt;
    EpiIn ei;
    if (VAR == V_FULL && direct) epi_in<4>(ei, s, row0, w, nt, lane, 0);
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int n = w + i * 4;
        if (n >= nt) break;
        int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int4 q = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
            v.x += q.x;
            v.y += q.y;
            v.z += q.z;
            v.w += q.w;
        }
        int* pa = s.acc + size_t(n) * s.n128 + row0;
        if (direct) {
            if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(pa) = v;
            else epi_a8_rows_sb(s, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
        } else {
            red_add(pa, v.x);
            red_add(pa + 1, v.y);
            red_add(pa + 2, v.z);
            red_add(pa + 3, v.w);
        }
    }
    if (VAR == V_FULL && !direct) {
        __syncthreads();
        if (tid == 0) {
            const unsigned add = unsigned(b - a);
            *flag = (arrive_acq_rel(s.cnt + blk, add) + add == unsigned(s.kt)) ? 1u : 0u;
        }
        __syncthreads();
        if (*flag) {
            epi_in<4>(ei, s, row0, w, nt, lane, 0);
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                const int n = w + i * 4;
                if (n >= nt) break;
                int* pa = s.acc + size_t(n) * s.n128 + row0;
                const int4 v = ld_cg4(pa);
                st_cg4(pa, make_int4(0, 0, 0, 0));
                epi_a8_rows_sb(s, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
            }
            if (tid == 0) s.cnt[blk] = 0;
        }
    }
    __syncthreads();
}

template <class Dec, int VAR, int NTX, bool PIPE2 = false, class Segs, class VT = NoVsTab>
FQ_DEV void gdec_sk_small_body(const Segs& segs, int nseg, int rows, const VT& vt = VT{}) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + 4 * 8 * NTX * RSTR);
    if (nseg <= 0 || rows <= 0) return;
    int tot = 0;
    for (int i = 0; i < nseg; ++i) tot += (segs[i].n128 >> 7) * segs[i].kt;
    if (tot <= 0) return;
    const int ctas = int(gridDim.x), me = int(blockIdx.x);
    auto bnd = [&](int idx) {
        if (idx <= 0) return 0;
        if (idx >= ctas) return tot;
        const int raw = int((int64_t(idx) * tot) / ctas);
        const int r = (raw + 2) & ~3;
        return r < tot ? r : tot;
    };
    const int t0 = bnd(me), t1 = bnd(me + 1);
    if (t0 >= t1 || t0 >= tot) return;
    int si = 0, base = 0;
    while (si + 1 < nseg && t0 >= base + (segs[si].n128 >> 7) * segs[si].kt) {
        base += (segs[si].n128 >> 7) * segs[si].kt;
        ++si;
    }
    int t = t0;
    while (t < t1) {
        const Seg& s = segs[si];
        const int nb = s.n128 >> 7, kt = s.kt;
        const int seg_end = base + nb * kt;
        const int end = t1 < seg_end ? t1 : seg_end;
        while (t < end) {
            const int lt = t - base;
            const int blk = lt / kt, it0 = blk * kt;
            const int a = lt - it0, b = kt < end - base - it0 ? kt : end - base - it0;
            const int nt = rows < 8 * NTX ? rows : 8 * NTX;
            if constexpr (NTX == 2) {
                if (nt > 8) dec_sk_small_cta<Dec, VAR, 2, 2, PIPE2>(s, nt, blk, a, b, red, flag, vt.at(si));
                else dec_sk_small_cta<Dec, VAR, 1, 2, PIPE2>(s, nt, blk, a, b, red, flag, vt.at(si));
            } else {
                dec_sk_small_cta<Dec, VAR, 1, 1, PIPE2>(s, nt, blk, a, b, red, flag, vt.at(si));
            }
            t = base + it0 + b;
        }
        base = seg_end;
        ++si;
    }
}

}  // namespace tf_fitq
