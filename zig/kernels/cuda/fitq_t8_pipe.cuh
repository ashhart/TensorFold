// FITQ plain8 (T8) half-tile software pipeline: overlaps c=0..7 (j=0..3) with c=8..15 (j=4..7).
#pragma once
#include <type_traits>
#include "fitq_codes.cuh"

namespace tf_fitq {

template <class D, class = void> struct T8HalfPipeOf { static constexpr bool v = false; };
template <class D> struct T8HalfPipeOf<D, decltype(void(D::T8_HALF_PIPE))> { static constexpr bool v = D::T8_HALF_PIPE; };
template <class Dec> __host__ __device__ constexpr bool dec_t8_half_pipe() { return T8HalfPipeOf<Dec>::v; }

// Warp loop for T8 (64 words = 16 uint4s): two 32-word half-tile buffers (64 regs total, zero reg growth).
template <int NT, bool SKIP_EMPTY_STORE>
FQ_DEV void t8_half_pipe_warp(const Seg& s, int nt, int blk, int kt0, int kt1, int kstep, int lane, int* red, int r0 = 0) {
    constexpr int WCH = 16, HALF_W = 32, HALF_CH = 8;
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
    const uint4* wp = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * WCH * 32 + lane;
    auto load_half = [&](int kt, int half, uint32_t (&wh)[HALF_W]) {
        const uint4* p = wp + (size_t(kt) * WCH + half * HALF_CH) * 32;
#pragma unroll
        for (int c = 0; c < HALF_CH; ++c) {
            const uint4 v = ldg_stream16(p + c * 32);
            wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
        }
    };
    auto load_x = [&](int kt, uint4 (&b)[NT]) {
#pragma unroll
        for (int n = 0; n < NT; ++n) b[n] = ldg_b16(xp[n] + kt * KSPAN);
    };
    auto compute_half = [&](int j0, const uint32_t (&wh)[HALF_W], const uint4 (&b)[NT]) {
#pragma unroll
        for (int f = 0; f < FF; ++f)
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) {
                uint32_t a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = wh[REG(dj, f, i)];
#pragma unroll
                for (int n = 0; n < NT; ++n) mma_u8(acc[j0 + dj][n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
            }
    };
    uint32_t wh[2][HALF_W];
    uint4 bq[2][NT];
    if (kt0 < kt1) {
        load_half(kt0, 0, wh[0]);
        load_x(kt0, bq[0]);
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += kstep) {
            load_half(kt, 1, wh[1]);
            compute_half(0, wh[0], bq[0]);
            const int kn = kt + kstep;
            if (kn < kt1) {
                load_half(kn, 0, wh[0]);
                load_x(kn, bq[1]);
            }
            compute_half(4, wh[1], bq[0]);
            if (kn < kt1) {
#pragma unroll
                for (int n = 0; n < NT; ++n) bq[0][n] = bq[1][n];
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if constexpr (SKIP_EMPTY_STORE) {
                if (col >= nt) continue;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                    make_int4(acc[2 * q][n][c], acc[2 * q][n][2 + c], acc[2 * q + 1][n][c], acc[2 * q + 1][n][2 + c]);
        }
}

// Compact 32 KiB 2-half reduction decode for plain8 at 17..32 rows (occ86=2 on 99 KiB GPUs, zero spills).
template <int NT, bool HALF_PIPE>
FQ_DEV void t8_dec_acc(const Seg& s, int nt, int blk, int kt0, int kt1, int kstep, int lane, int (&acc)[FJ][NT][4]) {
    constexpr int WCH = 16, HALF_W = 32, HALF_CH = 8;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < FJ; ++j) for (int n = 0; n < NT; ++n) for (int r = 0; r < 4; ++r) acc[j][n][r] = 0;
    const int8_t* xp[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int slot = 8 * n + g;
        xp[n] = slot < nt ? s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t : fq_zero_x + 16 * t;
    }
    const uint4* wp = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * WCH * 32 + lane;
    if constexpr (HALF_PIPE) {
        auto load_half = [&](int kt, int half, uint32_t (&wh)[HALF_W]) {
            const uint4* p = wp + (size_t(kt) * WCH + half * HALF_CH) * 32;
#pragma unroll
            for (int c = 0; c < HALF_CH; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
            }
        };
        auto load_x = [&](int kt, uint4 (&b)[NT]) {
#pragma unroll
            for (int n = 0; n < NT; ++n) b[n] = ldg_b16(xp[n] + kt * KSPAN);
        };
        auto compute_half = [&](int j0, const uint32_t (&wh)[HALF_W], const uint4 (&b)[NT]) {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wh[REG(dj, f, i)];
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_u8(acc[j0 + dj][n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
                }
        };
        uint32_t wh[2][HALF_W];
        uint4 bq[2][NT];
        if (kt0 < kt1) {
            load_half(kt0, 0, wh[0]);
            load_x(kt0, bq[0]);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += kstep) {
                load_half(kt, 1, wh[1]);
                compute_half(0, wh[0], bq[0]);
                const int kn = kt + kstep;
                if (kn < kt1) { load_half(kn, 0, wh[0]); load_x(kn, bq[1]); }
                compute_half(4, wh[1], bq[0]);
                if (kn < kt1) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) bq[0][n] = bq[1][n];
                }
            }
        }
    } else {
        uint32_t wd[64];
        uint4 bq[NT];
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint4* p = wp + size_t(kt) * WCH * 32;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 x = ldg_stream16(p + c * 32);
                wd[4 * c] = x.x; wd[4 * c + 1] = x.y; wd[4 * c + 2] = x.z; wd[4 * c + 3] = x.w;
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) bq[n] = ldg_b16(xp[n] + kt * KSPAN);
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int j = 0; j < FJ; ++j) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wd[REG(j, f, i)];
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_u8(acc[j][n], a, f ? bq[n].z : bq[n].x, f ? bq[n].w : bq[n].y);
                }
        }
    }
}

template <int VAR, int NT, bool HALF_PIPE>
FQ_DEV void dec_plain8_4c_cta(const Seg& s, int nt, int lu, int* red, unsigned* flag) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ks = lu % s.nks, blk = lu / s.nks;
    const int kt0 = ks * s.kts, kt1 = min(s.kt, kt0 + s.kts);
    int acc[FJ][NT][4];
    t8_dec_acc<NT, HALF_PIPE>(s, nt, blk, kt0 + w, kt1, 4, lane, acc);
    const int row0 = blk * 128 + 4 * lane;
    EpiIn ei;
    if constexpr (VAR == V_FULL) if (s.nks == 1) epi_in<4>(ei, s, row0, w, nt, lane, 0);
    int* wred = red + w * 16 * RSTR;
    auto do_half = [&](auto h_tag) {
        constexpr int HALF = decltype(h_tag)::value;
        constexpr int N0 = 2 * HALF;
        constexpr int N1 = (N0 + 2 < NT) ? (N0 + 2) : NT;
        if (N0 * 8 >= nt) return;
#pragma unroll
        for (int n = N0; n < N1; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = 8 * (n - N0) + 2 * t + c;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    *reinterpret_cast<int4*>(wred + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                        make_int4(acc[2 * q][n][c], acc[2 * q][n][2 + c], acc[2 * q + 1][n][c], acc[2 * q + 1][n][2 + c]);
            }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ln = w + i * 4, gn = 16 * HALF + ln;
            if (gn >= nt) break;
            int4 vsum = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int4 p = *reinterpret_cast<const int4*>(red + k * 16 * RSTR + ln * RSTR + ((4 * lane) ^ rsw(ln)));
                vsum.x += p.x; vsum.y += p.y; vsum.z += p.z; vsum.w += p.w;
            }
            int* pa = s.acc + size_t(gn) * s.n128 + row0;
            if (s.nks == 1) {
                if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(pa) = vsum;
                else epi_a8_rows_sb(s, gn, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, 4 * HALF + i), __shfl_sync(0xffffffffu, ei.mg, 4 * HALF + i), lane, vsum);
            } else {
                red_add(pa, vsum.x); red_add(pa + 1, vsum.y); red_add(pa + 2, vsum.z); red_add(pa + 3, vsum.w);
            }
        }
        if constexpr (HALF == 0) __syncthreads();
    };
    do_half(std::integral_constant<int, 0>{});
    do_half(std::integral_constant<int, 1>{});
    if constexpr (VAR == V_FULL) {
        if (s.nks > 1) {
            __syncthreads();
            if (threadIdx.x == 0) {
                const unsigned add = unsigned(kt1 - kt0);
                *flag = (arrive_acq_rel(s.cnt + blk, add) + add == unsigned(s.kt)) ? 1u : 0u;
            }
            __syncthreads();
            if (*flag) {
                epi_in<4>(ei, s, row0, w, nt, lane, 0);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int n = w + i * 4;
                    if (n >= nt) break;
                    int* pa = s.acc + size_t(n) * s.n128 + row0;
                    const int4 vsum = ld_cg4(pa);
                    st_cg4(pa, make_int4(0, 0, 0, 0));
                    epi_a8_rows_sb(s, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, vsum);
                }
                if (threadIdx.x == 0) s.cnt[blk] = 0;
            }
        }
    }
    __syncthreads();
}

template <int VAR>
FQ_DEV void gdec_plain8_4c_body(const SegTab& segs, int nseg, int rows) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + 4 * 16 * RSTR);
    if (nseg <= 0) return;
    const int total = segs[nseg - 1].unit0 + segs[nseg - 1].units;
    int si = 0;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
        while (u >= segs[si].unit0 + segs[si].units) ++si;
        const int nt = rows > 0 ? rows : segs[si].ntok;
        if (nt > 24) dec_plain8_4c_cta<VAR, 4, false>(segs[si], nt, u - segs[si].unit0, red, flag);
        else dec_plain8_4c_cta<VAR, 3, true>(segs[si], nt, u - segs[si].unit0, red, flag);
    }
}

}  // namespace tf_fitq
