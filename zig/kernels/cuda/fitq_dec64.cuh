// FITQ 33-64 verify rows with each weight tile read once (tf_fitq_dec_<code>_8p).
#pragma once
#include "fitq_gpre.cuh"

namespace tf_fitq {

template <int N> FQ_DEV void cp_async_wait_n() { tf_common::cp_wait<N>(); }
// a warp's index as a type (d64_loop's body is instantiated once per warp: its row groups are compile-time)
template <int V> struct D64Warp { static constexpr int value = V; };

// fitq.zig dec64Shared mirrors these three (a comptime table of every code's bytes)
constexpr int D64_BUDGET = 49152;
template <class Dec> __host__ __device__ constexpr int d64_stage_bytes() { return Dec::WORDS * 128 + 64 * KSPAN; }
template <class Dec> __host__ __device__ constexpr int d64_stages() {
    const int p = D64_BUDGET / d64_stage_bytes<Dec>();
    return p < 3 ? 3 : p > 8 ? 8 : p;
}
// the stages or the sums plane, whichever is larger, then the last arriver's flag
template <class Dec> __host__ __device__ constexpr int d64_smem() {
    const int pipe = d64_stages<Dec>() * d64_stage_bytes<Dec>(), plane = 64 * RSTR * 4;
    return (pipe > plane ? pipe : plane) + 16;
}

// k-tiles kt0 .. kt1 - 1 of block blk for nt token rows (NT n8 tiles); warp w's sums to the plane red (= sm)
template <class Dec, int NT>
FQ_DEV void d64_loop(const Seg& s, int nt, int blk, int kt0, int kt1, int w, int lane, uint8_t* sm, int* red) {
    constexpr int W = Dec::WORDS, WCH = W / 4, SB = d64_stage_bytes<Dec>(), PST = d64_stages<Dec>();
    const int tid = threadIdx.x, g = lane >> 2, t = lane & 3;
    // a k-tile's fills: the weight tile's WCH x 32 pieces of 16 bytes, the activation tile's 256 (2 a thread: rows ti
    const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(s.w) + size_t(blk) * s.kt * (WCH * 32 * 16);
    const int xr0 = tid >> 2, xpc = tid & 3;
    const bool xr0in = xr0 < nt, xr1in = xr0 + 32 < nt;
    const int8_t* xs0 = s.xq + size_t(xr0in ? (s.tok_in ? s.tok_in[xr0] : xr0) : 0) * s.ldx + 16 * xpc;
    const int8_t* xs1 = s.xq + size_t(xr1in ? (s.tok_in ? s.tok_in[xr0 + 32] : xr0 + 32) : 0) * s.ldx + 16 * xpc;
    auto fill = [&](int kt, int st) {
        uint8_t* ws = sm + st * SB;
        const uint8_t* src = wsrc + size_t(kt) * (WCH * 32 * 16);
#pragma unroll
        for (int i = 0; i < (WCH * 32 + 127) / 128; ++i) {
            const int p = tid + 128 * i;
            if (p < WCH * 32) cp_async16(ws + p * 16, src + p * 16, 16);
        }
        uint8_t* xb = ws + W * 128;
        cp_async16(xb + xr0 * KSPAN + 16 * xpc, xs0 + kt * KSPAN, xr0in ? 16 : 0);
        if (NT > 4) cp_async16(xb + (xr0 + 32) * KSPAN + 16 * xpc, xs1 + kt * KSPAN, xr1in ? 16 : 0);
    };
    int acc[2][NT][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][n][r] = 0;
    // prologue: PST - 1 k-tiles in flight (empty groups past kt1 keep the wait counts right)
#pragma unroll
    for (int i = 0; i < PST - 1; ++i) {
        if (kt0 + i < kt1) fill(kt0 + i, i);
        cp_async_commit();
    }
    int st = 0;
#pragma unroll 1
    for (int kt = kt0; kt < kt1; ++kt) {
        cp_async_wait_n<PST - 2>();
        __syncthreads();   // k-tile kt staged for all; every warp is past k-tile kt - 1, whose stage refills now
        const int nf = kt + PST - 1, sf = st == 0 ? PST - 1 : st - 1;
        if (nf < kt1) fill(nf, sf);
        cp_async_commit();
        const uint8_t* ws = sm + st * SB;
        const uint8_t* xb = ws + W * 128;
        uint32_t wv[W];
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(ws + (c * 32 + lane) * 16);
            wv[4 * c] = v.x; wv[4 * c + 1] = v.y; wv[4 * c + 2] = v.z; wv[4 * c + 3] = v.w;
        }
        uint4 b[NT];   // token tile n's row g, bytes 16 t .. 16 t + 15 (both IMMA k halves): conflict-free LDS.128
#pragma unroll
        for (int n = 0; n < NT; ++n) b[n] = *reinterpret_cast<const uint4*>(xb + (8 * n + g) * KSPAN + 16 * t);
        // warp w's MMAs (its row groups compile-time: one instance per warp). The barriers stay outside the per-warp
        auto mmas = [&](auto wi) {
            constexpr int WI = decltype(wi)::value;
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    uint32_t a[4];
                    tile_regs<Dec>(wv, 2 * WI + jj, f, a);
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_u8(acc[jj][n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
                }
        };
        switch (w) {
            case 0: mmas(D64Warp<0>{}); break;
            case 1: mmas(D64Warp<1>{}); break;
            case 2: mmas(D64Warp<2>{}); break;
            default: mmas(D64Warp<3>{}); break;
        }
        st = st + 1 == PST ? 0 : st + 1;
    }
    cp_async_wait_n<0>();
    __syncthreads();   // every warp off the stages: they become the sums plane
    // token column 8 n + 2 t + c, block rows 16 g + 4 w .. + 3 = acc[0][n][c], acc[0][n][2 + c], acc[1][n][c], acc[1]
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * w) ^ rsw(col))) =
                make_int4(acc[0][n][c], acc[0][n][2 + c], acc[1][n][c], acc[1][n][2 + c]);
        }
}

// one unit (128-row block x k split) for nt (1-64) token rows, then dec_cta's 9-64-row epilogue on the one plane
template <class Dec, int VAR>
FQ_DEV void d64_cta(const Seg& s, int nt, int lu, uint8_t* sm, unsigned* flag) {
    constexpr int WPC = 4, RW = 64 / WPC;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int ks = lu % s.nks, blk = lu / s.nks;
    const int kt0 = ks * s.kts, kt1 = min(s.kt, kt0 + s.kts);
    int* red = reinterpret_cast<int*>(sm);
    switch ((nt + 7) >> 3) {   // the n8 token tiles the rows need (the engine routes 33-64 rows here)
        case 8: d64_loop<Dec, 8>(s, nt, blk, kt0, kt1, w, lane, sm, red); break;
        case 7: d64_loop<Dec, 7>(s, nt, blk, kt0, kt1, w, lane, sm, red); break;
        case 6: d64_loop<Dec, 6>(s, nt, blk, kt0, kt1, w, lane, sm, red); break;
        case 5: d64_loop<Dec, 5>(s, nt, blk, kt0, kt1, w, lane, sm, red); break;
        default: d64_loop<Dec, 4>(s, nt, blk, kt0, kt1, w, lane, sm, red); break;
    }
    __syncthreads();
    const bool direct = s.nks == 1;
    const int row0 = blk * 128 + 4 * lane;
    EpiIn ei;
    if constexpr (VAR == V_FULL) if (direct) epi_in<WPC>(ei, s, row0, w, nt, lane, 0);
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int n = w + i * WPC;
        if (n >= nt) break;
        const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
        int* pa = s.acc + size_t(n) * s.n128 + row0;
        if (direct) {
            if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(pa) = v;
            else epi_a8_rows_sb(s, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
        } else {
            red_add(pa, v.x); red_add(pa + 1, v.y); red_add(pa + 2, v.z); red_add(pa + 3, v.w);
        }
    }
    if (VAR == V_FULL && !direct) {
        __syncthreads();
        if (tid == 0) {
            const unsigned add = unsigned(kt1 - kt0);
            *flag = (arrive_acq_rel(s.cnt + blk, add) + add == unsigned(s.kt)) ? 1u : 0u;
        }
        __syncthreads();
        if (*flag) {
            epi_in<WPC>(ei, s, row0, w, nt, lane, 0);
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                const int n = w + i * WPC;
                if (n >= nt) break;
                int* pa = s.acc + size_t(n) * s.n128 + row0;
                const int4 v = ld_cg4(pa);
                st_cg4(pa, make_int4(0, 0, 0, 0));
                epi_a8_rows_sb(s, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
            }
            if (tid == 0) s.cnt[blk] = 0;
        }
    }
    __syncthreads();   // the plane and flag are the CTA's next unit's stages
}

// Persistent CTAs of 4 warps over every segment's units; rows > 0 overrides ntok (1-64). A launch with less dynamic s
template <class Dec, int VAR, class Segs>
FQ_DEV void gdec64_body(const Segs& segs, int nseg, int rows) {
    extern __shared__ int4 dec_sm[];
    unsigned dyn;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
    if (dyn < unsigned(d64_smem<Dec>())) __trap();
    uint8_t* sm = reinterpret_cast<uint8_t*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(sm + d64_smem<Dec>() - 16);
    if (nseg <= 0) return;
    const int total = segs[nseg - 1].unit0 + segs[nseg - 1].units;
    int si = 0;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
        while (u >= segs[si].unit0 + segs[si].units) ++si;
        d64_cta<Dec, VAR>(segs[si], rows > 0 ? rows : segs[si].ntok, u - segs[si].unit0, sm, flag);
    }
}

}  // namespace tf_fitq
