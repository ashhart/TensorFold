// FITQ grouped routed experts core: structs, scan, segment builder, warp loop, self-plan, epilogue, fed row.
#pragma once
#include "fitq_gemv.cuh"
#include "fitq_rot.cuh"
#include "fitq_inputs.cuh"

namespace tf_fitq {

struct MoeW {
    const void* w;
    const uint16_t* srow;
    const uint32_t* osign;
    float g, c;
    int bo, pad;
};

struct MoeSide {
    const MoeW* w;
    int n, kt, n128;
    const int8_t* xq;
    int ldx;
    const float* xamax;
    const int* xsum;
    uint16_t* out;
    int ldo;
    int* acc;
    unsigned* cnt;
    Seg* segs;
};

struct MoePlan {
    const int* items;
    const int* counts;
    const int* members;
    int nitems, slots, experts;
    int* tok;
    int* sidx;
    const int* picks;
    int npairs;
};

// Exclusive prefix sum of v over the block, plus the block total.
__device__ __forceinline__ int moe_scan(int v, int* total) {
    __shared__ int wsum[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < int(blockDim.x >> 5) ? wsum[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        wsum[lane] = w;
    }
    __syncthreads();
    const int before = (warp ? wsum[warp - 1] : 0) + x - v;
    *total = wsum[31];
    __syncthreads();
    return before;
}

// Segment of item rows first .. first + ntok of expert matrix w (ntok 0: empty segment holding prefix only).
__device__ __forceinline__ void moe_seg(Seg& s, const MoeSide& m, const MoeW* w, int ntok, const int* tok_in, int xrow,
                                        int orow, int unit0) {
    Seg t = {};
    t.unit0 = unit0;
    t.b0 = unit0;
    t.nks = 1;
    if (ntok > 0) {
        t.w = w->w;
        t.kt = m.kt;
        t.kts = m.kt;
        t.N = m.n;
        t.n128 = m.n128;
        t.ntok = ntok;
        t.tok_in = tok_in;
        t.xq = m.xq + size_t(xrow) * m.ldx;
        t.ldx = m.ldx;
        t.xamax = m.xamax + xrow;
        t.xsum = m.xsum + xrow;
        t.acc = m.acc;
        t.cnt = m.cnt;
        t.out = m.out + size_t(orow) * m.ldo;
        t.ldo = m.ldo;
        t.srow = w->srow;
        t.osign = w->osign;
        t.bo = w->bo;
        t.g = w->g;
        t.c = w->c;
        t.units = m.n128 / 128;
    }
    s = t;
}

constexpr int GX_ITEMS = 256;
constexpr int GX_WARPS = 4;
constexpr int GX_NIB_CTAS = 4;
constexpr int GX_WIDE_WARPS = 8;
__host__ __device__ constexpr int gx_smem(int warps = GX_WARPS) { return warps * 8 * RSTR * 4; }

struct GxShared {
    int end[GX_ITEMS];
    int e[GX_ITEMS], first[GX_ITEMS], cnt[GX_ITEMS];
    Seg seg[2];
    int tok[2][TOKPAD];
};

#ifndef GX_U4_ROWS
#define GX_U4_ROWS 3
#endif

struct GxNoPre {
    FQ_DEV void operator()() const {}
};

// One warp over block blk, k-tiles kt0, kt0+kstep, ... < kt1, token slots r0 .. r0+7 of nt.
template <class Dec, bool XS = false, class Pre = GxNoPre, bool XLATE = false, bool PIPE = false>
FQ_DEV void gx_warp(const Seg& s, int r0, int nt, int blk, int kt0, int kt1, int kstep, int lane, int* red, Pre pre = {}) {
    static_assert(XS || !XLATE, "XLATE reads the shared-memory rows");
    constexpr int W = Dec::WORDS, WCH = W / 4;
    const int g = lane >> 2, t = lane & 3;
    int acc[FJ][4];
    int accs[dec_fq10_u4_twoacc<Dec>() ? FJ : 1][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0;
    if constexpr (dec_fq10_u4_twoacc<Dec>()) {
#pragma unroll
        for (int j = 0; j < FJ; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) accs[j][r] = 0;
    }
    const int slot = r0 + g;
    const bool u4 = dec_fq10_u4<Dec>() && nt - r0 <= GX_U4_ROWS;
    const U4Lane l(s, u4 ? nt - r0 : 0, lane, r0);
    const int8_t* xp = u4          ? l.xp
                       : slot < nt ? s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t
                                   : fq_zero_x + 16 * t;
    uint32_t wd[(W <= 32 || PIPE) ? 2 : 1][W];
    uint4 bq[(W <= 32 || PIPE) ? 2 : 1];
    const uint4* base = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * WCH * 32 + lane;
    auto loadw = [&](int kt, uint32_t (&w)[W]) {
        const uint4* p = base + size_t(kt) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(p + c * 32);
            w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w;
        }
    };
    auto loadx = [&](int kt, uint4& b) {
        if constexpr (XS && !XLATE) b = *reinterpret_cast<const uint4*>(xp + kt * KSPAN);
        else if constexpr (!XS) b = ldg_b16(xp + kt * KSPAN);
    };
    auto xrow = [&](int kt, const uint4& b) {
        if constexpr (XLATE) return *reinterpret_cast<const uint4*>(xp + kt * KSPAN);
        else return b;
    };
    auto load = [&](int kt, uint32_t (&w)[W], uint4& b) { loadw(kt, w); loadx(kt, b); };
    auto compute = [&](const uint32_t (&w)[W], const uint4& b) {
        if constexpr (dec_fq10_u4<Dec>()) {
            if (u4) return u4_fq10_tile_x<Dec>(acc, accs, w, l, b);
        }
#pragma unroll
        for (int f = 0; f < FF; ++f)
#pragma unroll
            for (int j = 0; j < FJ; ++j) {
                uint32_t a[4];
                tile_regs<Dec>(w, j, f, a);
                mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
            }
    };
    if constexpr (XS) {
        if (kt0 < kt1) loadw(kt0, wd[0]);
        pre();
        if (kt0 < kt1) loadx(kt0, bq[0]);
    }
    if constexpr (W <= 32 || PIPE) {
        if (!XS && kt0 < kt1) load(kt0, wd[0], bq[0]);
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += 2 * kstep) {
            const int k2 = kt + kstep;
            if (k2 < kt1) load(k2, wd[1], bq[1]);
            compute(wd[0], xrow(kt, bq[0]));
            if (k2 < kt1) {
                if (k2 + kstep < kt1) load(k2 + kstep, wd[0], bq[0]);
                compute(wd[1], xrow(k2, bq[1]));
            }
        }
    } else {
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += kstep) {
            if (!XS || kt != kt0) load(kt, wd[0], bq[0]);
            compute(wd[0], xrow(kt, bq[0]));
        }
    }
    if constexpr (dec_fq10_u4<Dec>()) {
        if (u4) {
            if constexpr (dec_fq10_u4_twoacc<Dec>()) u4_fq10_fold<Dec>(acc, accs);
            return u4_store(acc, red, nt - r0, lane);
        }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int col = 2 * t + c;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                make_int4(acc[2 * q][c], acc[2 * q][2 + c], acc[2 * q + 1][c], acc[2 * q + 1][2 + c]);
    }
}

constexpr int GX_PAIRS = 256;
constexpr int GX_TILE = 16;

// CTA-local router plan from picks (block 0 writes items, counts, and members for down).
template <bool ROW0 = false>
FQ_DEV int gx_plan(const MoePlan& p, int* mem, int* tmp, const int*& items) {
    const int P = p.npairs, tid = threadIdx.x;
    int *pk = tmp, *cq = tmp + GX_PAIRS, *head = tmp + 2 * GX_PAIRS, *it = tmp + 3 * GX_PAIRS;
    for (int q = tid; q < P; q += blockDim.x) {
        pk[q] = p.picks[q];
        head[q] = -1;
    }
    __syncthreads();
    for (int q = tid; q < P; q += blockDim.x) {
        const int e = pk[q];
        int below = 0, c = 0, rank = 0;
        for (int r = 0; r < P; ++r) {
            const int f = pk[r];
            below += f < e;
            c += f == e;
            rank += f == e && r < q;
        }
        mem[below + rank] = q;
        if (rank == 0) {
            head[below] = q;
            cq[below] = c;
        }
    }
    __syncthreads();
    int nit = 0, nexp = 0;
    for (int k0 = 0; k0 < P; k0 += blockDim.x) {
        const int k = k0 + tid;
        const int h = k < P ? head[k] : -1;
        const int c = h >= 0 ? cq[k] : 0;
        const int ni = h >= 0 ? (c + GX_TILE - 1) / GX_TILE : 0;
        int tot_pack;
        const int bef_pack = moe_scan(h >= 0 ? ((ni << 10) | 1) : 0, &tot_pack);
        if (h >= 0) {
            const int i0 = nit + (bef_pack >> 10);
            const int e = pk[h];
            for (int j = 0; j < ni; ++j) {
                const int off = j * GX_TILE;
                it[3 * (i0 + j)] = e;
                it[3 * (i0 + j) + 1] = k + off;
                it[3 * (i0 + j) + 2] = min(GX_TILE, c - off);
            }
        }
        nit += tot_pack >> 10;
        nexp += tot_pack & 1023;
    }
    __syncthreads();
    if (blockIdx.x == 0 && (!ROW0 || blockIdx.y == 0)) {
        int* out = const_cast<int*>(p.items);
        for (int j = tid; j < 3 * nit; j += blockDim.x) out[j] = it[j];
        for (int k = tid; k < P; k += blockDim.x) const_cast<int*>(p.members)[k] = mem[k];
        if (tid == 0) {
            const_cast<int*>(p.counts)[0] = nit;
            const_cast<int*>(p.counts)[1] = nexp;
        }
    }
    items = it;
    return nit;
}

FQ_DEV int gx_items(const MoePlan& p, const int* items, int live, int units, GxShared& sh) {
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = items[3 * i];
            first = items[3 * i + 1];
            cnt = items[3 * i + 2];
        }
        const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(real ? units : 0, &tot);
        base += tot;
        if (i < p.nitems) {
            sh.end[i] = before + (real ? units : 0);
            sh.e[i] = real ? e : -1;
            sh.first[i] = first;
            sh.cnt[i] = real ? cnt : 0;
        }
    }
    __syncthreads();
    return base;
}

FQ_DEV void gx_pairs(const MoePlan& p, const int* items, int live, const int* members) {
    for (int i = threadIdx.x >> 4; i < live; i += blockDim.x >> 4) {
        const int e = items[3 * i], first = items[3 * i + 1], cnt = items[3 * i + 2];
        const bool real = e >= 0 && e < p.experts && cnt > 0;
        for (int j = threadIdx.x & 15; j < cnt; j += 16) {
            p.tok[first + j] = real ? members[first + j] / p.slots : 0;
            p.sidx[first + j] = real ? e : 0;
        }
    }
}

// A8 epilogue into bf16 s.out (gate_up) or widened fp32 y (down).
FQ_DEV void gx_epi(const Seg& s, int blk, int n, int xr, int lane, int4 v, float* y) {
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = row0 < s.N ? *reinterpret_cast<const uint2*>(s.srow + row0) : make_uint2(0u, 0u);
    const float cx = fmul(s.c, i2f(s.xsum[xr])), mg = fmul(s.xamax[xr], s.g);
    float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                  epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
    fwht_out(z, lane, s.bo);
    if (!y) return epi_store(s, n, row0, z);
    if (row0 >= s.N) return;
    if (s.osign) {
        const uint32_t sb = (s.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
    }
    *reinterpret_cast<float4*>(y + row0) = make_float4(bf2f_bits(f2bf_bits(z[0])), bf2f_bits(f2bf_bits(z[1])),
                                                       bf2f_bits(f2bf_bits(z[2])), bf2f_bits(f2bf_bits(z[3])));
}

constexpr int GF_ROWS = 4;
struct GxFeed {
    const uint16_t* x;
    int ldx, D, rows;
    const uint32_t* isign;
    int sstride;
};
__host__ __device__ constexpr int gf_smem(int D, int warps = GX_WARPS, int rows = GF_ROWS) { return gx_smem(warps) + rows * (D + 8); }

// Inline softcapped SwiGLU matching ink2o::actEval bit-for-bit (ACT_KIND=2).
FQ_DEV uint2 ink_act4(const __nv_bfloat16* g, const __nv_bfloat16* u, int k, float gc, float uc) {
    const uint2 g4 = __ldg(reinterpret_cast<const uint2*>(g + k));
    const uint2 u4 = __ldg(reinterpret_cast<const uint2*>(u + k));
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g4);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u4);
    __nv_bfloat16 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float raw = __bfloat162float(gp[i]);
        const float gv = gc * tanhf(raw / gc);
        const float uv = uc * tanhf(__bfloat162float(up[i]) / uc);
        o[i] = __float2bfloat16_rn(gv * (1.f / (1.f + expf(-raw))) * uv);
    }
    return *reinterpret_cast<const uint2*>(o);
}

// Inline FWHT + int8 quantization of one row (ACT_KIND: 0=none, 1=SiLU, 2=softcapped SwiGLU).
template <int BS, int ACT_KIND, int NW = GX_WARPS>
FQ_DEV void gf_row_impl(const uint16_t* src, int D, const uint32_t* sg, int8_t* dst, float* amax_out, int* sum_out, float gc, float uc) {
    constexpr int VL = BS / 32, MAXB = (12 + NW - 1) / NW;
    static_assert(BS >= 128 && BS <= 1024 && VL % 4 == 0, "fed producer geometry");
    __shared__ float r_mx[NW];
    __shared__ int r_sum[NW];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nb = D / BS;
    float x[MAXB][VL];
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < MAXB; ++i) {
        const int blk = w + NW * i, base = blk * BS + lane * VL;
        if (blk >= nb) break;
#pragma unroll
        for (int k = 0; k < VL; k += 4) {
            uint2 v;
            if constexpr (ACT_KIND == 1) {
                v = tf_q35::mlp_act4(reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<const __nv_bfloat16*>(src) + D, base + k);
            } else if constexpr (ACT_KIND == 2) {
                v = ink_act4(reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<const __nv_bfloat16*>(src) + D, base + k, gc, uc);
            } else {
                v = *reinterpret_cast<const uint2*>(src + base + k);
            }
            x[i][k] = bf2f_bits(uint16_t(v.x)); x[i][k + 1] = bf2f_bits(uint16_t(v.x >> 16));
            x[i][k + 2] = bf2f_bits(uint16_t(v.y)); x[i][k + 3] = bf2f_bits(uint16_t(v.y >> 16));
        }
        if (sg) {
#pragma unroll
            for (int j = 0; j < VL; ++j) x[i][j] = fneg_if(x[i][j], (sg[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
        }
#pragma unroll
        for (int h = 1; h < VL; h <<= 1)
#pragma unroll
            for (int j = 0; j < VL; ++j)
                if (!(j & h)) { const float a = x[i][j], b = x[i][j + h]; x[i][j] = fadd(a, b); x[i][j + h] = fsub(a, b); }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < VL; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[i][j], dl); x[i][j] = fadd(y, fneg_if(x[i][j], up)); }
        }
#pragma unroll
        for (int j = 0; j < VL; ++j) { const float a = fabsf(x[i][j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    float amax = r_mx[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < MAXB; ++i) {
        const int blk = w + NW * i, base = blk * BS + lane * VL;
        if (blk >= nb) break;
#pragma unroll
        for (int k = 0; k < VL; k += 4) {
            uint32_t r[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                r[q] = f2u(fadd(fmul(bad ? 0.f : x[i][k + q], s), 12582912.f));
                sum += int(int8_t(r[q] & 255u));
            }
            *reinterpret_cast<uint32_t*>(dst + base + k) = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        *amax_out = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *sum_out = tot;
    }
}

template <int BS, bool ACT, int NW = GX_WARPS>
FQ_DEV void gf_row(const uint16_t* src, int D, const uint32_t* sg, int8_t* dst, float* amax_out, int* sum_out) {
    gf_row_impl<BS, ACT ? 1 : 0, NW>(src, D, sg, dst, amax_out, sum_out, 0.f, 0.f);
}

}  // namespace tf_fitq
