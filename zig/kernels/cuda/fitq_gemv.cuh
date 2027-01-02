// FITQ decode path (<= 16 token rows): units of 128 rows x one K split, int32 split-K, last arriver A8 epilogue.
#pragma once
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
#include "common/fitq_mma.cuh"
#include "fitq_codes.cuh"

namespace tf_fitq {

enum Var { V_FULL = 0, V_ACC = 1 };

FQ_DEV void mma_u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    tf_fitq_mma::mma_u8(d, a, b0, b1);
}
FQ_DEV uint4 ldg_stream16(const void* p) { return tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(p)); }
FQ_DEV uint4 ldg_b16(const void* p) { return *reinterpret_cast<const uint4*>(p); }
FQ_DEV void red_add(int* p, int v) { asm volatile("red.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
FQ_DEV int4 ld_cg4(const int* p) {
    int4 r; asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r; }
FQ_DEV void st_cg4(int* p, int4 v) { asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
// A split's arrival on its block counter: release partials and acquire others' partials in one atomic.
FQ_DEV unsigned arrive_acq_rel(unsigned* p, unsigned v) {
    unsigned old; asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old; }

// Activation row of empty token slots (K <= 32768).
__device__ __align__(16) int8_t fq_zero_x[32768];

// Output-side inverse FWHT of blocks of bo rows (power of two <= 128); lane holds rows 4 lane .. 4 lane + 3.
FQ_DEV void fwht_out(float (&z)[4], int lane, int bo) {
    float a, b;
    if (bo >= 2) { a = z[0]; b = z[1]; z[0] = fadd(a, b); z[1] = fsub(a, b); a = z[2]; b = z[3]; z[2] = fadd(a, b); z[3] = fsub(a, b); }
    if (bo >= 4) { a = z[0]; b = z[2]; z[0] = fadd(a, b); z[2] = fsub(a, b); a = z[1]; b = z[3]; z[1] = fadd(a, b); z[3] = fsub(a, b); }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        if (4 * dl >= bo) break;
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) { const float y = __shfl_xor_sync(0xffffffffu, z[q], dl); z[q] = fadd(y, fneg_if(z[q], up)); }
    }
}
FQ_DEV uint32_t epi_signs(const Seg& s, int row0) {
    return s.osign && row0 < s.N ? (s.osign[row0 >> 5] >> (row0 & 31)) & 15u : 0u;
}
FQ_DEV void epi_store_sb(const Seg& s, int n, int row0, uint32_t sb, float (&z)[4]) {
    if (row0 >= s.N) return;
#pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
    *reinterpret_cast<uint2*>(s.out + size_t(n) * s.ldo + row0) =
        make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16), uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
}
FQ_DEV void epi_store(const Seg& s, int n, int row0, float (&z)[4]) { epi_store_sb(s, n, row0, epi_signs(s, row0), z); }
FQ_DEV void epi_a8_rows_sb(const Seg& s, int n, int row0, uint2 sv, uint32_t sb, float cx, float mg, int lane, int4 v) {
    float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                  epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
    fwht_out(z, lane, s.bo);
    epi_store_sb(s, n, row0, sb, z);
}
FQ_DEV void epi_a8_rows(const Seg& s, int n, int row0, uint2 sv, float cx, float mg, int lane, int4 v) {
    epi_a8_rows_sb(s, n, row0, sv, epi_signs(s, row0), cx, mg, lane, v);
}
FQ_DEV uint2 epi_scales(const Seg& s, int row0) {
    return row0 < s.N ? *reinterpret_cast<const uint2*>(s.srow + row0) : make_uint2(0u, 0u);
}
FQ_DEV void epi_a8(const Seg& s, int blk, int n, int xr, int lane, int4 v) {
    const int row0 = blk * 128 + 4 * lane;
    epi_a8_rows(s, n, row0, epi_scales(s, row0), fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g), lane, v);
}

// Epilogue inputs preloaded for a warp's token rows before storing outputs.
struct EpiIn { uint2 sv; uint32_t sb; float cx, mg; };
template <int WPC>
FQ_DEV void epi_in(EpiIn& e, const Seg& s, int row0, int w, int nt, int lane, int r0) {
    e.sv = epi_scales(s, row0);
    e.sb = epi_signs(s, row0);
    const int n = w + lane * WPC;
    e.cx = 0.0f;
    e.mg = 0.0f;
    if (n < nt) {
        const int xr = s.tok_in ? s.tok_in[r0 + n] : r0 + n;
        e.cx = fmul(s.c, i2f(s.xsum[xr]));
        e.mg = fmul(s.xamax[xr], s.g);
    }
}

// Shared partial sums [warp][token][128 rows], rows XOR-swizzled by 4 for conflict-free int4 access.
constexpr int RSTR = 128;
__host__ __device__ constexpr int dec_smem(int ntx, int wpc) { return wpc * 8 * ntx * RSTR * 4 + 16; }
FQ_DEV int rsw(int col) { return 4 * ((col >> 1) & 3); }

}  // namespace tf_fitq
#include "fitq_u4.cuh"
#include "fitq_t8_pipe.cuh"
namespace tf_fitq {

template <class D, class = void> struct Pipe1Of { static constexpr bool v = false; };
template <class D> struct Pipe1Of<D, decltype(void(D::PIPE1))> { static constexpr bool v = D::PIPE1; };
template <class Dec> __host__ __device__ constexpr bool dec_pipe1() { return Pipe1Of<Dec>::v; }

// One warp: 128-row block blk, k-tiles kt0, kt0+kstep, ... < kt1, nt token rows from r0; sums to red.
template <class Dec, int VAR, int NT, int NTX, bool PIPE2 = false, class V = NoVs>
FQ_DEV void dec_warp(const Seg& s, int nt, int blk, int kt0, int kt1, int kstep, int lane, int* red, V v = {}, int r0 = 0) {
    if constexpr (NT == 1 && NTX == 1 && dec_fq10_nt4<Dec>() > 0) {
        return row_warp_fq10_u4v<Dec, dec_fq10_nt4<Dec>(), Dec::FQ10_RING2>(s, nt, blk, kt0, kt1, kstep, lane, red, v.vsum, r0);
    }
    if constexpr (dec_t8_half_pipe<Dec>() && NT <= 2) {
        return t8_half_pipe_warp<NT, false>(s, nt, blk, kt0, kt1, kstep, lane, red, r0);
    }
    constexpr int W = Dec::WORDS, WCH = W / 4;
    const int g = lane >> 2, t = lane & 3;
    int acc[FJ][NT][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][n][r] = 0;
    const int8_t* xp[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int slot = 8 * n + g, row = r0 + slot;
        xp[n] = slot < nt ? s.xq + size_t(s.tok_in ? s.tok_in[row] : row) * s.ldx + 16 * t : fq_zero_x + 16 * t;
    }
    uint32_t wd[2][W];
    uint4 bq[2][NT];
    const size_t trow = size_t(blk) * s.kt;
    auto load = [&](int kt, uint32_t (&w)[W], uint4 (&b)[NT]) {
        const uint4* p = reinterpret_cast<const uint4*>(s.w) + (trow + kt) * WCH * 32 + lane;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 x = ldg_stream16(p + c * 32);
            w[4 * c] = x.x; w[4 * c + 1] = x.y; w[4 * c + 2] = x.z; w[4 * c + 3] = x.w;
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) b[n] = ldg_b16(xp[n] + kt * KSPAN);
    };
    auto compute = [&](const uint32_t (&w)[W], const uint4 (&b)[NT]) {
#pragma unroll
        for (int f = 0; f < FF; ++f)
#pragma unroll
            for (int j = 0; j < FJ; ++j) {
                uint32_t a[4];
                tile_regs<Dec>(w, j, f, a);
#pragma unroll
                for (int n = 0; n < NT; ++n) mma_u8(acc[j][n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
            }
    };
    constexpr bool PIPE = (NTX <= 2 && NT <= 2 && dec_pipe1<Dec>()) || (NT == 1 && NTX == 1 && W <= 24) || (PIPE2 && W <= 32);
    if constexpr (PIPE) {
        if (kt0 < kt1) load(kt0, wd[0], bq[0]);
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += 2 * kstep) {
            const int k2 = kt + kstep;
            if (k2 < kt1) load(k2, wd[1], bq[1]);
            compute(wd[0], bq[0]);
            if (k2 < kt1) {
                if (k2 + kstep < kt1) load(k2 + kstep, wd[0], bq[0]);
                compute(wd[1], bq[1]);
            }
        }
    } else {
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += kstep) {
            load(kt, wd[0], bq[0]);
            compute(wd[0], bq[0]);
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                    make_int4(acc[2 * q][n][c], acc[2 * q][n][2 + c], acc[2 * q + 1][n][c], acc[2 * q + 1][n][2 + c]);
        }
}

struct CtaScope {
    static FQ_DEV unsigned tid() { return threadIdx.x; }
    static FQ_DEV void sync(int) { __syncthreads(); }
};

// One unit (128-row block x K split) by WPC warps; token rows r0 .. r0+nt-1.
template <class Dec, int VAR, int NTX, int WPC, class Scope = CtaScope, bool PIPE2 = false, class V = NoVs, bool TIGHT = false>
FQ_DEV void dec_cta(const Seg& s, int nt, int lu, int* red, unsigned* flag, int h = 0, V v = {}, int r0 = 0) {
    constexpr int PL = 8 * NTX * RSTR;
    auto tid = Scope::tid();
    if constexpr (TIGHT) asm volatile("" : "+r"(tid));
    const int w = tid >> 5, lane = tid & 31;
    const int ks = lu % s.nks, blk = lu / s.nks;
    const int kt0 = ks * s.kts, kt1 = min(s.kt, kt0 + s.kts);
    if constexpr (NTX == 4) {
        if (nt > 24) dec_warp<Dec, VAR, 4, NTX, PIPE2>(s, nt, blk, kt0 + w, kt1, WPC, lane, red + w * PL, {}, r0);
        else dec_warp<Dec, VAR, 3, NTX, PIPE2>(s, nt, blk, kt0 + w, kt1, WPC, lane, red + w * PL, {}, r0);
    } else if constexpr (NTX == 2) {
        if (nt > 8) dec_warp<Dec, VAR, 2, NTX, PIPE2>(s, nt, blk, kt0 + w, kt1, WPC, lane, red + w * PL);
        else dec_warp<Dec, VAR, 1, NTX>(s, nt, blk, kt0 + w, kt1, WPC, lane, red + w * PL);
    } else {
        dec_warp<Dec, VAR, 1, NTX, false, V>(s, nt, blk, kt0 + w, kt1, WPC, lane, red + w * PL, v);
    }
    Scope::sync(h);
    const bool direct = s.nks == 1;
    if constexpr (NTX == 1) {
        for (int n = w; n < nt; n += WPC) {
            int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int4 p = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
            }
            int* pa = s.acc + size_t(n) * s.n128 + blk * 128 + 4 * lane;
            if (direct) {
                if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(pa) = vsum;
                else epi_a8(s, blk, n, s.tok_in ? s.tok_in[n] : n, lane, vsum);
            } else {
                red_add(pa, vsum.x); red_add(pa + 1, vsum.y); red_add(pa + 2, vsum.z); red_add(pa + 3, vsum.w);
            }
        }
        if (VAR == V_FULL && !direct) {
            Scope::sync(h);
            if (tid == 0) {
                const unsigned add = unsigned(kt1 - kt0);
                *flag = (arrive_acq_rel(s.cnt + blk, add) + add == unsigned(s.kt)) ? 1u : 0u;
            }
            Scope::sync(h);
            if (*flag) {
                for (int n = w; n < nt; n += WPC) {
                    int* pa = s.acc + size_t(n) * s.n128 + blk * 128 + 4 * lane;
                    const int4 vsum = ld_cg4(pa);
                    st_cg4(pa, make_int4(0, 0, 0, 0));
                    epi_a8(s, blk, n, s.tok_in ? s.tok_in[n] : n, lane, vsum);
                }
                if (tid == 0) s.cnt[blk] = 0;
            }
        }
    } else {
        constexpr int RW = (8 * NTX + WPC - 1) / WPC;
        const int row0 = blk * 128 + 4 * lane;
        EpiIn ei;
        if constexpr (VAR == V_FULL) if (direct) epi_in<WPC>(ei, s, row0, w, nt, lane, r0);
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            const int n = w + i * WPC;
            if (n >= nt) break;
            int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int4 p = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
                vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
            }
            int* pa = s.acc + size_t(r0 + n) * s.n128 + row0;
            if (direct) {
                if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(pa) = vsum;
                else epi_a8_rows_sb(s, r0 + n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, vsum);
            } else {
                red_add(pa, vsum.x); red_add(pa + 1, vsum.y); red_add(pa + 2, vsum.z); red_add(pa + 3, vsum.w);
            }
        }
        if (VAR == V_FULL && !direct) {
            Scope::sync(h);
            if (tid == 0) {
                const unsigned add = unsigned(kt1 - kt0);
                *flag = (arrive_acq_rel(s.cnt + blk + (r0 >> 5) * (s.n128 >> 7), add) + add == unsigned(s.kt)) ? 1u : 0u;
            }
            Scope::sync(h);
            if (*flag) {
                epi_in<WPC>(ei, s, row0, w, nt, lane, r0);
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    const int n = w + i * WPC;
                    if (n >= nt) break;
                    int* pa = s.acc + size_t(r0 + n) * s.n128 + row0;
                    const int4 vsum = ld_cg4(pa);
                    st_cg4(pa, make_int4(0, 0, 0, 0));
                    epi_a8_rows_sb(s, r0 + n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, vsum);
                }
                if (tid == 0) s.cnt[blk + (r0 >> 5) * (s.n128 >> 7)] = 0;
            }
        }
    }
    Scope::sync(h);
}

// Persistent CTAs over segment units; HALVES 2/4 repeat units in 32-row slices for L2 weight reuse.
template <class Dec, int VAR, int NTX, int WPC, int HALVES = 1, bool TIGHT = false, class Segs, class VT = NoVsTab>
FQ_DEV void gdec_body(const Segs& segs, int nseg, int rows, const VT& vt = VT{}) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + WPC * 8 * NTX * RSTR);
    if (nseg <= 0) return;
    const int parts = HALVES == 4 && rows > 0 && rows <= 96 ? 3 : HALVES;
    const int total = parts * (segs[nseg - 1].unit0 + segs[nseg - 1].units);
    int si = 0;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
        if constexpr (HALVES == 1) {
            while (u >= segs[si].unit0 + segs[si].units) ++si;
            dec_cta<Dec, VAR, NTX, WPC, CtaScope, false, decltype(vt.at(0)), TIGHT>(segs[si], rows > 0 ? rows : segs[si].ntok, u - segs[si].unit0, red, flag, 0, vt.at(si));
        } else {
            constexpr int HS = HALVES == 4 ? 2 : 1;
            const int uu = parts == 3 ? int(unsigned(u) / 3u) : u >> HS;
            const int half = parts == 3 ? u - 3 * uu : u & (HALVES - 1);
            while (uu >= segs[si].unit0 + segs[si].units) ++si;
            const int nt = (rows > 0 ? rows : segs[si].ntok) - 32 * half;
            if (nt <= 0) continue;
            dec_cta<Dec, VAR, NTX, WPC, CtaScope, false, decltype(vt.at(0))>(segs[si], min(32, nt), uu - segs[si].unit0, red, flag, 0, vt.at(si), 32 * half);
        }
    }
}

}  // namespace tf_fitq
