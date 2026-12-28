// FITQ mixed-code planner, lean single-unit occ=3 body, self-plan, and parallel prefill table builder.
#pragma once
#include "fitq_grouped.cuh"

constexpr int MIX_MAX = 8;

// mx.code[g]: group g's code id (fitq_plan.zig Code: 0..7), mx.of[e]: expert e's group.
struct MoeMix {
    const uint8_t* of;
    int n;
    uint8_t code[MIX_MAX];
};

namespace mix10 {

// Pre-compact per-group packed items + counts + tok/sidx in parallel (grid = ngu + ndn + 1, block = 256).
__device__ __forceinline__ void run_mix_plan(const tf_fitq::MoePlan& p, const uint8_t* gu_of, int ngu,
                                             const uint8_t* dn_of, int ndn, unsigned* out_items, int* out_counts,
                                             int stride) {
    using namespace tf_fitq;
    const int live = min(p.counts[0], p.nitems);
    const int b = blockIdx.x;
    if (b == 0) {
        for (int i = threadIdx.x >> 4; i < live; i += blockDim.x >> 4) {
            const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
            const bool real = e >= 0 && e < p.experts && cnt > 0;
            for (int j = threadIdx.x & 15; j < cnt; j += 16) {
                p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
                p.sidx[first + j] = real ? e : 0;
            }
        }
        return;
    }
    const bool is_dn = (b - 1) >= ngu;
    const int g = is_dn ? (b - 1 - ngu) : (b - 1);
    const uint8_t* of = is_dn ? dn_of : gu_of;
    const int slot = (is_dn ? MIX_MAX : 0) + g;
    unsigned* dst = out_items + size_t(slot) * stride;
    int base = 0;
    for (int i0 = 0; i0 < live; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0 && of[e] == g;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) dst[before] = gx_pack(e, cnt, first);
    }
    if (threadIdx.x == 0) out_counts[slot] = base;
}

// Ultra-lean single-unit-per-CTA mixed body (occ=3; shared Seg/tok hoisted out of switch).
template <class Dec, bool DOWN>
__device__ __forceinline__ void lean_u1_body(const tf_fitq::MoePlan& p, const tf_fitq::Seg& s, int blk, int first,
                                             int cnt, int* red, float* __restrict__ y, int ldy) {
    using namespace tf_fitq;
    constexpr int NW = GX_WARPS, PL = 8 * RSTR;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int r0 = 0; r0 < cnt; r0 += 8) {
        gx_warp<Dec>(s, r0, cnt, blk, w, s.kt, NW, lane, red + w * PL);
        __syncthreads();
        const int nr = min(8, cnt - r0);
        for (int n = w; n < nr; n += NW) {
            int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int kk = 0; kk < NW; ++kk) {
                const int4 q = *reinterpret_cast<const int4*>(red + kk * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
            }
            if constexpr (DOWN) gx_epi(s, blk, r0 + n, r0 + n, lane, v, y + size_t(p.members[first + r0 + n]) * ldy);
            else gx_epi(s, blk, r0 + n, s.tok_in[r0 + n], lane, v, nullptr);
        }
        if (r0 + 8 < cnt) __syncthreads();
    }
}

template <bool DOWN>
__device__ __forceinline__ void run_lean_u1(const tf_fitq::MoePlan& p, const tf_fitq::MoeSide& m, float* y, int ldy,
                                            const MoeMix& mx, const unsigned* items, const int* gcnt, int stride) {
    using namespace tf_fitq;
    extern __shared__ int4 dec_sm[];
    __shared__ Seg sh_seg;
    __shared__ int sh_tok[DOWN ? 1 : TOKPAD];
    int* red = reinterpret_cast<int*>(dec_sm);
    const int units = m.n128 / 128;
    const int b = blockIdx.x;
    int cbase = 0, g = 0;
    for (; g < mx.n; ++g) {
        const int tot = gcnt[g] * units;
        if (b < cbase + tot) break;
        cbase += tot;
    }
    if (g >= mx.n) return;
    const int u = b - cbase;
    const int k = u / units, blk = u - k * units;
    const unsigned it = items[size_t(g) * stride + k];
    const int e = int(it & 2047u), cnt = int((it >> 11) & 31u), first = int(it >> 16);
    const int tid = threadIdx.x;
    if (tid == 0) moe_seg(sh_seg, m, m.w + e, cnt, DOWN ? nullptr : sh_tok, DOWN ? first : 0, first, k * units);
    if (!DOWN && tid < cnt) sh_tok[tid] = p.members[first + tid] / p.slots;
    __syncthreads();
#define TF_FITQ_LEAN_CASE(ID, DEC) case ID: lean_u1_body<DEC, DOWN>(p, sh_seg, blk, first, cnt, red, y, ldy); break;
    switch (mx.code[g]) {
        TF_FITQ_LEAN_CASE(0, SyAv4f4)
        TF_FITQ_LEAN_CASE(1, SyAvT2p5)
        TF_FITQ_LEAN_CASE(2, SyAvT3)
        TF_FITQ_LEAN_CASE(3, Fq10T3p5Gx)
        TF_FITQ_LEAN_CASE(4, Fq10T4Gx)
        TF_FITQ_LEAN_CASE(5, Fq10T5Gx)
        TF_FITQ_LEAN_CASE(6, Fq10T6Gx)
        TF_FITQ_LEAN_CASE(7, T8)
        TF_FITQ_LEAN_CASE(8, Fq20Fq2Gx)
        TF_FITQ_LEAN_CASE(9, Fq20Fq2p5Gx)
        TF_FITQ_LEAN_CASE(10, Fq20Fq3Gx)
        TF_FITQ_LEAN_CASE(11, Fq20Fq6Gx)
        TF_FITQ_LEAN_CASE(12, Fq20Fq5p5Gx)
        default: break;
    }
#undef TF_FITQ_LEAN_CASE
}

// Single-CTA fused self-plan + per-group lean plan + tok/sidx for <= GX_PAIRS pairs (eliminates router.route).
__device__ __forceinline__ void run_mix_selfplan(const tf_fitq::MoePlan& p, const uint8_t* gu_of, int ngu,
                                                 const uint8_t* dn_of, int ndn, unsigned* out_items, int* out_counts,
                                                 int stride) {
    using namespace tf_fitq;
    __shared__ int mem[GX_PAIRS];
    __shared__ int tmp[6 * GX_PAIRS];
    __shared__ unsigned raw_it[GX_PAIRS];
    __shared__ uint8_t raw_gu[GX_PAIRS], raw_dn[GX_PAIRS];
    const int* items = p.items;
    const int live = min(gx_plan<false>(p, mem, tmp, items), p.nitems);
    gx_pairs(p, items, live, mem);
    for (int i = threadIdx.x; i < live; i += blockDim.x) {
        const int e = items[3 * i], first = items[3 * i + 1], cnt = items[3 * i + 2];
        const bool real = e >= 0 && e < p.experts && cnt > 0;
        raw_it[i] = real ? gx_pack(e, cnt, first) : 0u;
        raw_gu[i] = real ? gu_of[e] : 255;
        raw_dn[i] = real ? dn_of[e] : 255;
    }
    __syncthreads();
    // Warp-parallel per-group compaction (8 warps in parallel via __ballot_sync, zero __syncthreads()!).
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    const int total_groups = ngu + ndn;
    for (int grp = warp; grp < total_groups; grp += nwarps) {
        const bool is_dn = grp >= ngu;
        const int g = is_dn ? (grp - ngu) : grp;
        const uint8_t* rg = is_dn ? raw_dn : raw_gu;
        const int slot = (is_dn ? MIX_MAX : 0) + g;
        unsigned* dst = out_items + size_t(slot) * stride;
        int base = 0;
        for (int i0 = 0; i0 < live; i0 += 32) {
            const int i = i0 + lane;
            const bool take = i < live && rg[i] == g;
            const unsigned mask = __ballot_sync(0xffffffffu, take);
            if (take) {
                const int before = base + __popc(mask & ((1u << lane) - 1u));
                dst[before] = raw_it[i];
            }
            base += __popc(mask);
        }
        if (lane == 0) out_counts[slot] = base;
    }
}

// Parallel single-launch mixed prefill table builder (grid = ngu + ndn + 1, block = 256).
__device__ __forceinline__ void run_mix_tables(const tf_fitq::MoePlan& p, const tf_fitq::MoeSide& gu,
                                               const tf_fitq::MoeSide& dn, const uint8_t* gu_of, int ngu,
                                               const uint8_t* dn_of, int ndn, tf_fitq::Seg* segs_gu_mix,
                                               tf_fitq::Seg* segs_dn_mix, int seg_stride) {
    using namespace tf_fitq;
    const int live = min(p.counts[0], p.nitems);
    const int b = blockIdx.x;
    if (b == 0) {
        for (int i = threadIdx.x >> 4; i < live; i += blockDim.x >> 4) {
            const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
            const bool real = e >= 0 && e < p.experts && cnt > 0;
            for (int j = threadIdx.x & 15; j < cnt; j += 16) {
                p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
                p.sidx[first + j] = real ? e : 0;
            }
        }
        return;
    }
    const bool is_dn = (b - 1) >= ngu;
    const int g = is_dn ? (b - 1 - ngu) : (b - 1);
    const uint8_t* of = is_dn ? dn_of : gu_of;
    const MoeSide& sd = is_dn ? dn : gu;
    Seg* out_segs = (is_dn ? segs_dn_mix : segs_gu_mix) + size_t(g) * seg_stride;
    const int per_u = sd.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0 && of[e] == g;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) {
            moe_seg(out_segs[before], sd, sd.w + e, cnt, is_dn ? nullptr : (p.tok + first), is_dn ? first : 0, first, before * per_u);
        }
    }
    const int end_u = base * per_u;
    for (int i = base + threadIdx.x; i < p.nitems; i += blockDim.x) {
        moe_seg(out_segs[i], sd, nullptr, 0, nullptr, 0, 0, end_u);
    }
}

// Parallel unified mixed prefill table builder (grid=18, block=256): 0..15 tok/sidx, 16 gu segs+codes, 17 dn.
__device__ __forceinline__ void run_pre_tables(const tf_fitq::MoePlan& p, const tf_fitq::MoeSide& gu,
                                               const tf_fitq::MoeSide& dn, const MoeMix& mx_gu, const MoeMix& mx_dn,
                                               uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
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
    const MoeMix& mx = is_dn ? mx_dn : mx_gu;
    const MoeSide& sd = is_dn ? dn : gu;
    uint8_t* out_codes = is_dn ? codes_dn : codes_gu;
    const int per_u = sd.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) {
            moe_seg(sd.segs[before], sd, sd.w + e, cnt, is_dn ? nullptr : (p.tok + first), is_dn ? first : 0, first, before * per_u);
            out_codes[before] = mx.code[mx.of[e]];
        }
    }
    if (threadIdx.x == 0) live_out[is_dn ? 1 : 0] = base;
}

// Split unified prefill table builder (grid=18, block=256): partitions <=64-tok items [0..lo) and >64-tok [lo..lo+hi).
__device__ __forceinline__ void run_pre_tables_split(const tf_fitq::MoePlan& p, const tf_fitq::MoeSide& gu,
                                                     const tf_fitq::MoeSide& dn, const MoeMix& mx_gu, const MoeMix& mx_dn,
                                                     uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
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
    const MoeMix& mx = is_dn ? mx_dn : mx_gu;
    const MoeSide& sd = is_dn ? dn : gu;
    uint8_t* out_codes = is_dn ? codes_dn : codes_gu;
    const int per_u = sd.n128 / 128;
    int tot_lo = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, cnt = 0;
        if (i < live) { e = p.items[3 * i]; cnt = p.items[3 * i + 2]; }
        const bool is_lo = i < live && e >= 0 && e < p.experts && cnt > 0 && cnt <= 64;
        int t;
        moe_scan(is_lo ? 1 : 0, &t);
        tot_lo += t;
    }
    int base_lo = 0, base_hi = tot_lo;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) { e = p.items[3 * i]; first = p.items[3 * i + 1]; cnt = p.items[3 * i + 2]; }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        const bool is_lo = take && cnt <= 64;
        const bool is_hi = take && cnt > 64;
        int t_lo, t_hi;
        const int pos_lo = base_lo + moe_scan(is_lo ? 1 : 0, &t_lo);
        const int pos_hi = base_hi + moe_scan(is_hi ? 1 : 0, &t_hi);
        base_lo += t_lo;
        base_hi += t_hi;
        if (take) {
            const int dst = is_lo ? pos_lo : pos_hi;
            moe_seg(sd.segs[dst], sd, sd.w + e, cnt, is_dn ? nullptr : (p.tok + first), is_dn ? first : 0, first, dst * per_u);
            out_codes[dst] = mx.code[mx.of[e]];
        }
    }
    if (threadIdx.x == 0) {
        live_out[is_dn ? 1 : 0] = base_lo;
        live_out[is_dn ? 3 : 2] = base_hi - tot_lo;
    }
}

}  // namespace mix10
