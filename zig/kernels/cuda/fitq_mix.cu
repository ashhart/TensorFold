// FITQ mixed-code routed experts (fitq_moe.zig Mix): compact 1D chunked decode, fused 1-row, single-launch verify.
#include "fitq_inputs.cuh"
#include "fitq_mix_plan.cuh"
#include "fitq_moe_u1.cuh"

using tf_fitq::MoePlan;
using tf_fitq::MoeSide;

__device__ __forceinline__ tf_fitq::GxShared& mix_shared() {
    __shared__ tf_fitq::GxShared sh;
    return sh;
}
__device__ __forceinline__ int* mix_members() {
    __shared__ int mem[tf_fitq::GX_PAIRS];
    return mem;
}
struct MixItems {
    int e[tf_fitq::GX_ITEMS], first[tf_fitq::GX_ITEMS], cnt[tf_fitq::GX_ITEMS];
    uint8_t grp[tf_fitq::GX_ITEMS];
};
__device__ __forceinline__ MixItems& mix_raw() {
    __shared__ MixItems r;
    return r;
}

__device__ __forceinline__ void mix_load(const MoePlan& p, const int* items, int live, const uint8_t* of, MixItems& r) {
    for (int i = threadIdx.x; i < p.nitems; i += blockDim.x) {
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = items[3 * i];
            first = items[3 * i + 1];
            cnt = items[3 * i + 2];
        }
        const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
        r.e[i] = real ? e : -1;
        r.first[i] = first;
        r.cnt[i] = real ? cnt : 0;
        r.grp[i] = real ? of[e] : 255;
    }
    __syncthreads();
}

__device__ __forceinline__ int mix_items(const MoePlan& p, const MixItems& r, int units, int g, tf_fitq::GxShared& sh) {
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool real = i < p.nitems && r.grp[i] == g;
        int tot;
        const int before = base + tf_fitq::moe_scan(real ? units : 0, &tot);
        base += tot;
        if (i < p.nitems) {
            sh.end[i] = before + (real ? units : 0);
            sh.e[i] = real ? r.e[i] : -1;
            sh.first[i] = r.first[i];
            sh.cnt[i] = real ? r.cnt[i] : 0;
        }
    }
    __syncthreads();
    return base;
}

__device__ __forceinline__ void mix_totals(const MoePlan& p, const MixItems& r, int units, int ng, int* gtot) {
    if (threadIdx.x < 32) {
        int c[MIX_MAX] = {};
        for (int i0 = 0; i0 < p.nitems; i0 += 32) {
            const int i = i0 + threadIdx.x;
            const int gi = i < p.nitems ? r.grp[i] : 255;
#pragma unroll
            for (int k = 0; k < MIX_MAX; ++k) c[k] += __popc(__ballot_sync(0xffffffffu, gi == k));
        }
        if (threadIdx.x < ng) {
#pragma unroll
            for (int k = 0; k < MIX_MAX; ++k)
                if (k == int(threadIdx.x)) gtot[k] = c[k] * units;
        }
    }
    __syncthreads();
}

namespace mix10 {

// Contiguous unit range [u0, u1) of one code group for decode-size calls (<= 16 rows).
template <class Dec, bool DOWN, bool PIPE = false>
__device__ __forceinline__ void body_range(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy,
                                           const int* members, int u0, int u1) {
    using namespace tf_fitq;
    constexpr int NW = GX_WARPS, PL = 8 * RSTR;
    extern __shared__ int4 dec_sm[];
    GxShared& sh = mix_shared();
    int* red = reinterpret_cast<int*>(dec_sm);
    const int units = m.n128 / 128, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int u = u0;
    if (u >= u1) return;
    int si = 0, b = 0;
    auto item_of = [&](int uu, int i) { while (uu >= sh.end[i]) ++i; return i; };
    auto fill = [&](int i, int bb) {
        const int e = sh.e[i], first = sh.first[i], cnt = sh.cnt[i];
        if (tid == 0) moe_seg(sh.seg[bb], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[bb], DOWN ? first : 0, first, sh.end[i] - units);
        if (!DOWN && tid < cnt) sh.tok[bb][tid] = members[first + tid] / p.slots;
    };
    si = item_of(u, si);
    fill(si, 0);
    __syncthreads();
    for (; u < u1; ++u, b ^= 1) {
        const Seg& s = sh.seg[b];
        const int nt = s.ntok, blk = u - s.unit0, first = sh.first[si];
        for (int r0 = 0; r0 < nt; r0 += 8) {
            gx_warp<Dec, false, GxNoPre, false, PIPE>(s, r0, nt, blk, w, s.kt, NW, lane, red + w * PL);
            __syncthreads();
            const int un = u + 1;
            if (r0 + 8 >= nt && un < u1) fill(item_of(un, si), b ^ 1);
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
        if (u + 1 < u1) si = item_of(u + 1, si);
    }
}

template <bool DOWN, bool PIPE_WIDE = false>
__device__ __forceinline__ void run_1d(const MoePlan& p, const MoeSide& m, float* y, int ldy, const MoeMix& mx, int chunk) {
    using namespace tf_fitq;
    extern __shared__ int4 dec_sm[];
    GxShared& sh = mix_shared();
    int* red = reinterpret_cast<int*>(dec_sm);
    MixItems& raw = mix_raw();
    __shared__ int gtot[MIX_MAX];
    const int units = m.n128 / 128;
    const int* items = p.items;
    const int* members = p.members;
    int live = 0;
    if (!DOWN && p.picks) {
        int* mem = mix_members();
        live = min(gx_plan<false>(p, mem, red, items), p.nitems);
        members = mem;
    } else {
        live = min(p.counts[0], p.nitems);
    }
    if (!DOWN && blockIdx.x == 0) gx_pairs(p, items, live, members);
    mix_load(p, items, live, mx.of, raw);
    mix_totals(p, raw, units, mx.n, gtot);
    const int b = blockIdx.x;
    int cbase = 0, g = 0;
    for (; g < mx.n; ++g) {
        const int cg = (gtot[g] + chunk - 1) / chunk;
        if (b < cbase + cg) break;
        cbase += cg;
    }
    if (g >= mx.n) return;
    const int total = mix_items(p, raw, units, g, sh);
    const int u0 = (b - cbase) * chunk;
    const int u1 = min(u0 + chunk, total);
#define TF_FITQ_MIX10_CASE(ID, DEC, PP) case ID: body_range<DEC, DOWN, PP>(p, m, y, ldy, members, u0, u1); break;
    switch (mx.code[g]) {
        TF_FITQ_MIX10_CASE(0, SyAv4f4, false)
        TF_FITQ_MIX10_CASE(1, SyAvT2p5, false)
        TF_FITQ_MIX10_CASE(2, SyAvT3, false)
        TF_FITQ_MIX10_CASE(3, Fq10T3p5Gx, false)
        TF_FITQ_MIX10_CASE(4, Fq10T4Gx, false)
        TF_FITQ_MIX10_CASE(5, Fq10T5Gx, PIPE_WIDE)
        TF_FITQ_MIX10_CASE(6, Fq10T6Gx, PIPE_WIDE)
        TF_FITQ_MIX10_CASE(7, T8, PIPE_WIDE)
        TF_FITQ_MIX10_CASE(8, Fq20Fq2Gx, false)
        TF_FITQ_MIX10_CASE(9, Fq20Fq2p5Gx, false)
        TF_FITQ_MIX10_CASE(10, Fq20Fq3Gx, false)
        TF_FITQ_MIX10_CASE(11, Fq20Fq6Gx, PIPE_WIDE)
        TF_FITQ_MIX10_CASE(12, Fq20Fq5p5Gx, PIPE_WIDE)
        default: break;
    }
#undef TF_FITQ_MIX10_CASE
}

// One unit of a 1-row fed call (gate_up at BS=512 or down with SiLU/softcap at BS=128).
template <class Dec, bool DOWN, int BS, int NW, bool PIPE = false, int ACT_KIND = DOWN ? 1 : 0>
__device__ __forceinline__ void fed_unit(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy,
                                         const tf_fitq::GxFeed& f, int lu, const int* members,
                                         tf_fitq::GxShared& sh, int* red, int8_t* fx, float* famax, int* fsum,
                                         float gc = 0.f, float uc = 0.f) {
    using namespace tf_fitq;
    constexpr int PL = 8 * RSTR;
    const int units = m.n128 / 128, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int si = 0;
    while (lu >= sh.end[si]) ++si;
    const int e = sh.e[si], first = sh.first[si], cnt = sh.cnt[si];
    if (tid == 0) {
        moe_seg(sh.seg[0], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[0], DOWN ? first : 0, first, sh.end[si] - units);
        sh.seg[0].xq = fx;
        sh.seg[0].ldx = f.D;
        sh.seg[0].xamax = famax;
        sh.seg[0].xsum = fsum;
    }
    if (!DOWN && tid < cnt) sh.tok[0][tid] = members[first + tid] / p.slots;
    __syncthreads();
    const Seg& s = sh.seg[0];
    const int nt = s.ntok, blk = lu - s.unit0;
    const uint32_t* sg = DOWN && f.isign ? f.isign + size_t(e) * f.sstride : f.isign;
    for (int r0 = 0; r0 < nt; r0 += 8) {
        const bool need = r0 == 0;
        auto pre = [&] {
            if (!need) return;
            if constexpr (DOWN) {
                for (int r = 0; r < nt; ++r) gf_row_impl<BS, ACT_KIND, NW>(f.x + size_t(first + r) * f.ldx, f.D, sg, fx + r * f.D, famax + r, fsum + r, gc, uc);
            } else {
                for (int r = 0; r < f.rows; ++r) gf_row_impl<BS, 0, NW>(f.x + size_t(r) * f.ldx, f.D, sg, fx + r * f.D, famax + r, fsum + r, 0.f, 0.f);
            }
        };
        gx_warp<Dec, true, decltype(pre), false, PIPE>(s, r0, nt, blk, w, s.kt, NW, lane, red + w * PL, pre);
        __syncthreads();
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

template <bool DOWN, int BS, int NW, bool PIPE_WIDE = false, int ACT_KIND = DOWN ? 1 : 0>
__device__ __forceinline__ void run_fed(const MoePlan& p, const MoeSide& m, float* y, int ldy, const MoeMix& mx,
                                        const tf_fitq::GxFeed& f, float gc = 0.f, float uc = 0.f) {
    using namespace tf_fitq;
    extern __shared__ int4 dec_sm[];
    GxShared& sh = mix_shared();
    int* red = reinterpret_cast<int*>(dec_sm);
    const int frows = DOWN ? GF_ROWS : f.rows;
    int8_t* fx = reinterpret_cast<int8_t*>(dec_sm) + gx_smem(NW);
    float* famax = reinterpret_cast<float*>(fx + frows * f.D);
    int* fsum = reinterpret_cast<int*>(famax + frows);
    __shared__ int gtot[MIX_MAX];
    MixItems& raw = mix_raw();
    const int units = m.n128 / 128;
    const int* items = p.items;
    const int* members = p.members;
    int live;
    if (!DOWN && p.picks) {
        int* mem = mix_members();
        live = min(gx_plan(p, mem, red, items), p.nitems);
        members = mem;
    } else {
        live = min(p.counts[0], p.nitems);
    }
    if (!DOWN && blockIdx.x == 0) gx_pairs(p, items, live, members);
    mix_load(p, items, live, mx.of, raw);
    mix_totals(p, raw, units, mx.n, gtot);
    const int u = blockIdx.x;
    int base = 0, g = 0;
    for (; g < mx.n; ++g) {
        if (u < base + gtot[g]) break;
        base += gtot[g];
    }
    if (g >= mx.n) return;
    mix_items(p, raw, units, g, sh);
#define TF_FITQ_MIX10F_CASE(ID, DEC, PP) case ID: fed_unit<DEC, DOWN, BS, NW, PP, ACT_KIND>(p, m, y, ldy, f, u - base, members, sh, red, fx, famax, fsum, gc, uc); break;
    switch (mx.code[g]) {
        TF_FITQ_MIX10F_CASE(0, SyAv4f4, false)
        TF_FITQ_MIX10F_CASE(1, SyAvT2p5, false)
        TF_FITQ_MIX10F_CASE(2, SyAvT3, false)
        TF_FITQ_MIX10F_CASE(3, Fq10T3p5Gx, false)
        TF_FITQ_MIX10F_CASE(4, Fq10T4Gx, false)
        TF_FITQ_MIX10F_CASE(5, Fq10T5Gx, PIPE_WIDE)
        TF_FITQ_MIX10F_CASE(6, Fq10T6Gx, PIPE_WIDE)
        TF_FITQ_MIX10F_CASE(7, T8, PIPE_WIDE)
        TF_FITQ_MIX10F_CASE(8, Fq20Fq2Gx, false)
        TF_FITQ_MIX10F_CASE(9, Fq20Fq2p5Gx, false)
        TF_FITQ_MIX10F_CASE(10, Fq20Fq3Gx, false)
        TF_FITQ_MIX10F_CASE(11, Fq20Fq6Gx, PIPE_WIDE)
        TF_FITQ_MIX10F_CASE(12, Fq20Fq5p5Gx, PIPE_WIDE)
        default: break;
    }
#undef TF_FITQ_MIX10F_CASE
}

// Single-launch mixed verify (17..128 rows, <= GX_VITEMS items).
struct MixVShared {
    unsigned raw_item[tf_fitq::GX_VITEMS];
    uint8_t raw_grp[tf_fitq::GX_VITEMS];
    unsigned grp_item[tf_fitq::GX_VITEMS];
    tf_fitq::Seg seg[2];
    int first[2];
    int tok[2][tf_fitq::TOKPAD];
};
__device__ __forceinline__ MixVShared& mix_vshared() {
    __shared__ MixVShared v;
    return v;
}

template <class Dec, bool DOWN>
__device__ __forceinline__ void vbody_range(const MoePlan& p, const MoeSide& m, float* __restrict__ y, int ldy,
                                            MixVShared& sh, int u0, int u1) {
    using namespace tf_fitq;
    constexpr int NW = GX_WARPS, PL = 8 * RSTR;
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    const int units = m.n128 / 128, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (u0 >= u1) return;
    auto fill = [&](int uu, int bb) {
        const int k = uu / units;
        const unsigned it = sh.grp_item[k];
        const int e = int(it & 2047u), cnt = int((it >> 11) & 31u), first = int(it >> 16);
        if (tid == 0) {
            moe_seg(sh.seg[bb], m, m.w + e, cnt, DOWN ? nullptr : sh.tok[bb], DOWN ? first : 0, first, k * units);
            sh.first[bb] = first;
        }
        if (!DOWN && tid < cnt) sh.tok[bb][tid] = p.members[first + tid] / p.slots;
    };
    fill(u0, 0);
    __syncthreads();
    for (int u = u0, b = 0; u < u1; ++u, b ^= 1) {
        const Seg& s = sh.seg[b];
        const int nt = s.ntok, blk = u - s.unit0, first = sh.first[b];
        for (int r0 = 0; r0 < nt; r0 += 8) {
            gx_warp<Dec>(s, r0, nt, blk, w, s.kt, NW, lane, red + w * PL);
            __syncthreads();
            const int un = u + 1;
            if (r0 + 8 >= nt && un < u1) fill(un, b ^ 1);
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
}

template <bool DOWN>
__device__ __forceinline__ void run_v10(const MoePlan& p, const MoeSide& m, float* y, int ldy, const MoeMix& mx, int chunk) {
    using namespace tf_fitq;
    MixVShared& sh = mix_vshared();
    __shared__ int gtot[MIX_MAX];
    const int units = m.n128 / 128;
    const int live = min(p.counts[0], p.nitems);
    if (!DOWN) gx_vpairs(p);
    for (int i = threadIdx.x; i < live; i += blockDim.x) {
        const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
        const bool real = e >= 0 && e < p.experts && cnt > 0;
        sh.raw_item[i] = real ? gx_pack(e, cnt, first) : 0u;
        sh.raw_grp[i] = real ? mx.of[e] : 255;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int c[MIX_MAX] = {};
        for (int i0 = 0; i0 < live; i0 += 32) {
            const int i = i0 + threadIdx.x;
            const int gi = i < live ? sh.raw_grp[i] : 255;
#pragma unroll
            for (int k = 0; k < MIX_MAX; ++k) c[k] += __popc(__ballot_sync(0xffffffffu, gi == k));
        }
        if (threadIdx.x < mx.n) {
#pragma unroll
            for (int k = 0; k < MIX_MAX; ++k)
                if (k == int(threadIdx.x)) gtot[k] = c[k] * units;
        }
    }
    __syncthreads();
    const int b = blockIdx.x;
    int cbase = 0, g = 0;
    for (; g < mx.n; ++g) {
        const int cg = (gtot[g] + chunk - 1) / chunk;
        if (b < cbase + cg) break;
        cbase += cg;
    }
    if (g >= mx.n) return;
    int base = 0;
    for (int i0 = 0; i0 < live; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool take = i < live && sh.raw_grp[i] == g;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) sh.grp_item[before] = sh.raw_item[i];
    }
    __syncthreads();
    const int total = base * units;
    const int u0 = (b - cbase) * chunk;
    const int u1 = min(u0 + chunk, total);
#define TF_FITQ_MIXV10_CASE(ID, DEC) case ID: vbody_range<DEC, DOWN>(p, m, y, ldy, sh, u0, u1); break;
    switch (mx.code[g]) {
        TF_FITQ_MIXV10_CASE(0, SyAv4f4)
        TF_FITQ_MIXV10_CASE(1, SyAvT2p5)
        TF_FITQ_MIXV10_CASE(2, SyAvT3)
        TF_FITQ_MIXV10_CASE(3, Fq10T3p5Gx)
        TF_FITQ_MIXV10_CASE(4, Fq10T4Gx)
        TF_FITQ_MIXV10_CASE(5, Fq10T5Gx)
        TF_FITQ_MIXV10_CASE(6, Fq10T6Gx)
        TF_FITQ_MIXV10_CASE(7, T8)
        TF_FITQ_MIXV10_CASE(8, Fq20Fq2Gx)
        TF_FITQ_MIXV10_CASE(9, Fq20Fq2p5Gx)
        TF_FITQ_MIXV10_CASE(10, Fq20Fq3Gx)
        TF_FITQ_MIXV10_CASE(11, Fq20Fq6Gx)
        TF_FITQ_MIXV10_CASE(12, Fq20Fq5p5Gx)
        default: break;
    }
#undef TF_FITQ_MIXV10_CASE
}

}  // namespace mix10

#define TF_FITQ_MIX_LB __launch_bounds__(32 * tf_fitq::GX_WARPS, 2)
#define TF_FITQ_MIX_LB3 __launch_bounds__(32 * tf_fitq::GX_WARPS, 3)

extern "C" __global__ void TF_FITQ_MIX_LB tf_fitq_moe_gum10(MoePlan p, MoeSide gu, MoeMix mx, int chunk) {
    mix10::run_1d<false>(p, gu, nullptr, 0, mx, chunk);
}
extern "C" __global__ void TF_FITQ_MIX_LB tf_fitq_moe_gum10_p(MoePlan p, MoeSide gu, MoeMix mx, int chunk) {
    mix10::run_1d<false, true>(p, gu, nullptr, 0, mx, chunk);
}
extern "C" __global__ void TF_FITQ_MIX_LB tf_fitq_moe_dnm10(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int chunk) {
    mix10::run_1d<true>(p, dn, y, ldy, mx, chunk);
}
extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WARPS, 2) tf_fitq_moe_gumf10_f512(MoePlan p, MoeSide gu, MoeMix mx, tf_fitq::GxFeed f) {
    mix10::run_fed<false, 512, tf_fitq::GX_WARPS>(p, gu, nullptr, 0, mx, f);
}
extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WIDE_WARPS) tf_fitq_moe_gum810_f512(MoePlan p, MoeSide gu, MoeMix mx, tf_fitq::GxFeed f) {
    mix10::run_fed<false, 512, tf_fitq::GX_WIDE_WARPS>(p, gu, nullptr, 0, mx, f);
}
extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WARPS, 2) tf_fitq_moe_dnmf10_f128(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, tf_fitq::GxFeed f) {
    mix10::run_fed<true, 128, tf_fitq::GX_WARPS>(p, dn, y, ldy, mx, f);
}
extern "C" __global__ void TF_FITQ_MIX_LB tf_fitq_moe_guvm10(MoePlan p, MoeSide gu, MoeMix mx, int chunk) {
    mix10::run_v10<false>(p, gu, nullptr, 0, mx, chunk);
}
extern "C" __global__ void TF_FITQ_MIX_LB tf_fitq_moe_dnvm10(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int chunk) {
    mix10::run_v10<true>(p, dn, y, ldy, mx, chunk);
}

// Pipelined lean single-unit mixed decode/verify, self-plan decode, and 1-row down projection kernels.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_mix_plan(MoePlan p, const uint8_t* gu_of, int ngu, const uint8_t* dn_of,
                                                                       int ndn, unsigned* out_items, int* out_counts, int stride) {
    mix10::run_mix_plan(p, gu_of, ngu, dn_of, ndn, out_items, out_counts, stride);
}
extern "C" __global__ void TF_FITQ_MIX_LB3 tf_fitq_moe_gu10_l3(MoePlan p, MoeSide gu, MoeMix mx, const unsigned* items, const int* gcnt, int stride) {
    mix10::run_lean_u1<false>(p, gu, nullptr, 0, mx, items, gcnt, stride);
}
extern "C" __global__ void TF_FITQ_MIX_LB3 tf_fitq_moe_dn10_l3(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, const unsigned* items, const int* gcnt, int stride) {
    mix10::run_lean_u1<true>(p, dn, y, ldy, mx, items, gcnt, stride);
}
extern "C" __global__ void TF_FITQ_MIX_LB3 tf_fitq_moe_gum10_l3(MoePlan p, MoeSide gu, MoeMix mx, int chunk) {
    mix10::run_1d<false>(p, gu, nullptr, 0, mx, chunk);
}
extern "C" __global__ void TF_FITQ_MIX_LB3 tf_fitq_moe_dnm10_l3(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int chunk) {
    mix10::run_1d<true>(p, dn, y, ldy, mx, chunk);
}
extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WARPS, 2) tf_fitq_moe_dnmf10_f128_p(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, tf_fitq::GxFeed f) {
    mix10::run_fed<true, 128, tf_fitq::GX_WARPS, true>(p, dn, y, ldy, mx, f);
}
extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WARPS, 2) tf_fitq_moe_dnmf10_f128_sc(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, tf_fitq::GxFeed f, float gc, float uc) {
    mix10::run_fed<true, 128, tf_fitq::GX_WARPS, true, 2>(p, dn, y, ldy, mx, f, gc, uc);
}

// Self-plan mixed MoE kernels: fused self-plan+mix_plan (<= 96 pairs) and parallel prefill mix_tables.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_mix_selfplan(MoePlan p, const uint8_t* gu_of, int ngu, const uint8_t* dn_of,
                                                                           int ndn, unsigned* out_items, int* out_counts, int stride) {
    mix10::run_mix_selfplan(p, gu_of, ngu, dn_of, ndn, out_items, out_counts, stride);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_mix_tables(MoePlan p, MoeSide gu, MoeSide dn, const uint8_t* gu_of, int ngu,
                                                                         const uint8_t* dn_of, int ndn, tf_fitq::Seg* segs_gu_mix,
                                                                         tf_fitq::Seg* segs_dn_mix, int seg_stride) {
    mix10::run_mix_tables(p, gu, dn, gu_of, ngu, dn_of, ndn, segs_gu_mix, segs_dn_mix, seg_stride);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_pre_tables(MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
                                                                         uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    mix10::run_pre_tables(p, gu, dn, mx_gu, mx_dn, codes_gu, codes_dn, live_out);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_pre_tables_split(MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
                                                                               uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    mix10::run_pre_tables_split(p, gu, dn, mx_gu, mx_dn, codes_gu, codes_dn, live_out);
}

// Zero-plan direct and inline-fed single-row routed MoE kernels (all 8 codes, <= 7 KiB SMEM).
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_moe_u1_w4p2_gu(MoePlan p, MoeSide gu, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<false, 4, true>(p, gu, nullptr, 0, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_moe_u1_w4p2_dn(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<true, 4, true>(p, dn, y, ldy, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(192, 2) tf_fitq_moe_u1_w6o2_gu(MoePlan p, MoeSide gu, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<false, 6, false>(p, gu, nullptr, 0, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(192, 2) tf_fitq_moe_u1_w6o2_dn(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<true, 6, false>(p, dn, y, ldy, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_moe_u1_w4o3_gu(MoePlan p, MoeSide gu, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<false, 4, false>(p, gu, nullptr, 0, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_moe_u1_w4o3_dn(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<true, 4, false>(p, dn, y, ldy, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_moe_u1_w8p1_gu(MoePlan p, MoeSide gu, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<false, 8, true>(p, gu, nullptr, 0, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_moe_u1_w8p1_dn(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, int topk, int sc) {
    mix10::run_u1_direct<true, 8, true>(p, dn, y, ldy, mx, topk, sc);
}
extern "C" __global__ void __launch_bounds__(192, 2) tf_fitq_moe_u1f_gu_w6o2(MoePlan p, MoeSide gu, MoeMix mx, tf_fitq::GxFeed f, int topk, int sc) {
    mix10::run_u1_fed<false, 6, false, 512, 0>(p, gu, nullptr, 0, mx, f, 0.f, 0.f, topk, sc);
}
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_moe_u1f_gu_w8p1(MoePlan p, MoeSide gu, MoeMix mx, tf_fitq::GxFeed f, int topk, int sc) {
    mix10::run_u1_fed<false, 8, true, 512, 0>(p, gu, nullptr, 0, mx, f, 0.f, 0.f, topk, sc);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_moe_u1f_dn_w4o3(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, tf_fitq::GxFeed f, int topk, int sc) {
    mix10::run_u1_fed<true, 4, false, 128, 1>(p, dn, y, ldy, mx, f, 0.f, 0.f, topk, sc);
}
extern "C" __global__ void __launch_bounds__(192, 2) tf_fitq_moe_u1f_dn_w6o2(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, tf_fitq::GxFeed f, int topk, int sc) {
    mix10::run_u1_fed<true, 6, false, 128, 1>(p, dn, y, ldy, mx, f, 0.f, 0.f, topk, sc);
}
extern "C" __global__ void __launch_bounds__(192, 2) tf_fitq_moe_u1f_dn_sc_w6o2(MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx, tf_fitq::GxFeed f, float gc, float uc, int topk, int sc) {
    mix10::run_u1_fed<true, 6, false, 128, 2>(p, dn, y, ldy, mx, f, gc, uc, topk, sc);
}
