// FITQ compact 1-row (1u) plain8 (T8Pipe) decode bodies:
// - t8_u1_body<8>: 8 warps (128 regs, 4 KiB SMEM, 0 spills), 2-half PDL prefetch + fitq_pdl_launch()
// - t8_u1_qtr_body<4>: 32-row quarter-block (4 warps, 87 regs, 512 B SMEM, 0 spills, 0 atomics, 4x CTAs for SM wave-fill)
#pragma once
#include "fitq_gemv.cuh"

namespace tf_fitq {

// 1-row plain8 half-pipelined body with NW warps and arbitrary nks splits (bit-exact with gdec_body<T8Pipe>).
template <int NW, int VAR = V_FULL>
FQ_DEV void t8_u1_body(const SegTab& segs, int nseg) {
    __shared__ int sm[NW][128];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int total = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    bool pdl_done = false;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
        int si = 0;
        while (si + 1 < nseg && u >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int lu = u - seg.unit0;
        const int nks = seg.nks, blk = lu / nks, split = lu - blk * nks;
        const int k_start = split * seg.kts, kt1 = min(seg.kt, k_start + seg.kts), kt0 = k_start + w;
        if (k_start >= seg.kt) continue;

        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] = 0;

        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * 16 * 32 + lane;
        auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
            const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x;
                wh[4 * c + 1] = v.y;
                wh[4 * c + 2] = v.z;
                wh[4 * c + 3] = v.w;
            }
        };
        uint32_t wh[2][32];
        uint4 bq[2];
        if (kt0 < kt1) {
            load_h(kt0, 0, wh[0]);
            load_h(kt0, 1, wh[1]);
        }
        if (!pdl_done) {
            fitq_pdl_wait();
            pdl_done = true;
        }
        const int xr = seg.tok_in ? fitq_pdl_dep(seg.tok_in)[0] : 0;
        const int8_t* xp = fitq_pdl_dep(seg.xq) + size_t(xr) * seg.ldx + 16 * t;
        auto load_x = [&](int kt) -> uint4 {
            return (g == 0) ? ldg_b16(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto comp_h = [&](int j0, const uint32_t (&wh_ref)[32], uint4 b) {
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wh_ref[REG(dj, f, i)];
                    mma_u8(acc[j0 + dj], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        };

        if (kt0 < kt1) {
            bq[0] = load_x(kt0);
            const int kn0 = kt0 + NW;
            comp_h(0, wh[0], bq[0]);
            if (kn0 < kt1) {
                load_h(kn0, 0, wh[0]);
                bq[1] = load_x(kn0);
            }
            comp_h(4, wh[1], bq[0]);
            if (kn0 < kt1) {
                bq[0] = bq[1];
#pragma unroll 1
                for (int kt = kn0; kt < kt1; kt += NW) {
                    load_h(kt, 1, wh[1]);
                    comp_h(0, wh[0], bq[0]);
                    const int kn = kt + NW;
                    if (kn < kt1) {
                        load_h(kn, 0, wh[0]);
                        bq[1] = load_x(kn);
                    }
                    comp_h(4, wh[1], bq[0]);
                    if (kn < kt1) bq[0] = bq[1];
                }
            }
        }
        if (u + int(gridDim.x) >= total) fitq_pdl_launch();
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(sm[w] + 16 * g + 4 * q) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
        if constexpr (NW > 1) __syncthreads();
        else __syncwarp();

        if (w == 0) {
            int4 v = *reinterpret_cast<const int4*>(sm[0] + 4 * lane);
#pragma unroll
            for (int k = 1; k < NW; ++k) {
                const int4 q = *reinterpret_cast<const int4*>(sm[k] + 4 * lane);
                v.x += q.x;
                v.y += q.y;
                v.z += q.z;
                v.w += q.w;
            }
            const int row0 = blk * 128 + 4 * lane;
            int* pa = seg.acc + blk * 128 + 4 * lane;
            if (nks == 1) {
                if constexpr (VAR == V_ACC) {
                    *reinterpret_cast<int4*>(pa) = v;
                } else {
                    const float cx = fmul(seg.c, i2f(seg.xsum[xr])), mg = fmul(seg.xamax[xr], seg.g);
                    epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                }
            } else {
                red_add(pa, v.x);
                red_add(pa + 1, v.y);
                red_add(pa + 2, v.z);
                red_add(pa + 3, v.w);
                if constexpr (VAR == V_FULL) {
                    __syncwarp();
                    int done = 0;
                    if (lane == 0) {
                        const unsigned add = kt1 > k_start ? unsigned(kt1 - k_start) : 0u;
                        done = (arrive_acq_rel(seg.cnt + blk, add) + add == unsigned(seg.kt)) ? 1 : 0;
                    }
                    if (__shfl_sync(0xffffffffu, done, 0)) {
                        const int4 tot = ld_cg4(pa);
                        st_cg4(pa, make_int4(0, 0, 0, 0));
                        if (lane == 0) seg.cnt[blk] = 0u;
                        const float cx = fmul(seg.c, i2f(seg.xsum[xr])), mg = fmul(seg.xamax[xr], seg.g);
                        epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, tot);
                    }
                }
            }
        }
        if constexpr (NW > 1) __syncthreads();
    }
}

// 32-row quarter-block 1-row plain8 body (4x CTAs for SM wave-fill, 0 atomics, 512 B SMEM, 0 spills, bo == 1 & nks == 1).
template <int NW>
FQ_DEV void t8_u1_qtr_body(const SegTab& segs, int nseg) {
    __shared__ int sm[NW][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int total_blks = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    const int total = total_blks * 4;
    bool pdl_done = false;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
        const int u_blk = u >> 2;
        const int qtr = u & 3;
        int si = 0;
        while (si + 1 < nseg && u_blk >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int blk = u_blk - seg.unit0;
        const int kt1 = seg.kt, kt0 = w;

        int acc[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] = 0;

        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * 16 * 32 + lane;
        auto load_q = [&](int kt, uint32_t (&wq)[16]) {
            const uint4* p = wp + (size_t(kt) * 16 + qtr * 4) * 32;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wq[4 * c] = v.x;
                wq[4 * c + 1] = v.y;
                wq[4 * c + 2] = v.z;
                wq[4 * c + 3] = v.w;
            }
        };
        uint32_t wq[2][16];
        uint4 bq[2];
        if (kt0 < kt1) {
            load_q(kt0, wq[0]);
            if (kt0 + NW < kt1) load_q(kt0 + NW, wq[1]);
        }
        if (!pdl_done) {
            fitq_pdl_wait();
            pdl_done = true;
        }
        const int xr = seg.tok_in ? fitq_pdl_dep(seg.tok_in)[0] : 0;
        const int8_t* xp = fitq_pdl_dep(seg.xq) + size_t(xr) * seg.ldx + 16 * t;
        auto load_x = [&](int kt) -> uint4 {
            return (g == 0) ? ldg_b16(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto comp_q = [&](const uint32_t (&wq_ref)[16], uint4 b) {
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int dj = 0; dj < 2; ++dj) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wq_ref[REG(dj, f, i)];
                    mma_u8(acc[dj], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        };

        if (kt0 < kt1) {
            bq[0] = load_x(kt0);
            const int kn0 = kt0 + NW;
            if (kn0 < kt1) bq[1] = load_x(kn0);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += 2 * NW) {
                const int k1 = kt + NW;
                const int k2 = kt + 2 * NW;
                const int k3 = kt + 3 * NW;
                comp_q(wq[0], bq[0]);
                if (k2 < kt1) {
                    load_q(k2, wq[0]);
                    bq[0] = load_x(k2);
                }
                if (k1 < kt1) {
                    comp_q(wq[1], bq[1]);
                    if (k3 < kt1) {
                        load_q(k3, wq[1]);
                        bq[1] = load_x(k3);
                    }
                }
            }
        }
        if (u + int(gridDim.x) >= total) fitq_pdl_launch();
        if (t == 0) {
            *reinterpret_cast<int4*>(sm[w] + 4 * g) =
                make_int4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
        }
        if constexpr (NW > 1) __syncthreads();
        else __syncwarp();

        if (w == 0 && lane < 8) {
            int4 v = *reinterpret_cast<const int4*>(sm[0] + 4 * lane);
#pragma unroll
            for (int k = 1; k < NW; ++k) {
                const int4 q = *reinterpret_cast<const int4*>(sm[k] + 4 * lane);
                v.x += q.x;
                v.y += q.y;
                v.z += q.z;
                v.w += q.w;
            }
            const int row0 = blk * 128 + 16 * lane + 4 * qtr;
            const float cx = fmul(seg.c, i2f(seg.xsum[xr])), mg = fmul(seg.xamax[xr], seg.g);
            epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
        }
        if constexpr (NW > 1) __syncthreads();
    }
}

}  // namespace tf_fitq
