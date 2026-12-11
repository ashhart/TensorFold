// Local-SMEM fused rot and non-atomic warp-partitioned-N split-K decode helpers.
#pragma once

namespace tf_fitq {

// Local-SMEM M=1 fused rot_2048 + non-atomic st_cg4 plain8_u1 (128t, MB=4, 10 KiB SMEM, 0 spills, 0 red_add).
FQ_DEV void rot_u1_plain8_2k_body(const SegTab& segs, int nseg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + 2048);
    __shared__ float s_amax, r_mx[4];
    __shared__ int s_sum, r_sum[4];
    rot_2048_4w_one<2048>(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(tmp);
    unsigned* flag = reinterpret_cast<unsigned*>(sm + 4 * 128);
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    const int total = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    for (int u = int(blockIdx.x); u < total; u += int(gridDim.x)) {
        int si = 0;
        while (si + 1 < nseg && u >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int lu = u - seg.unit0, nks = seg.nks, blk = lu / nks, split = lu - blk * nks;
        const int k_start = (split * seg.kt) / nks, kt1 = ((split + 1) * seg.kt) / nks, kt0 = k_start + w;
        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j) for (int r = 0; r < 4; ++r) acc[j][r] = 0;
        const int8_t* xp = s_xq + 16 * t;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * 16 * 32 + lane;
        auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
            const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
            }
        };
        auto load_x = [&](int kt) -> uint4 {
            return (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 bq) {
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a4[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a4[i] = wh[REG(dj, f, i)];
                    mma_u8(acc[j0 + dj], a4, f ? bq.z : bq.x, f ? bq.w : bq.y);
                }
        };
        uint32_t wh[2][32];
        uint4 bq[2];
        if (kt0 < kt1) {
            load_h(kt0, 0, wh[0]);
            bq[0] = load_x(kt0);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += 4) {
                load_h(kt, 1, wh[1]);
                comp_h(0, wh[0], bq[0]);
                const int kn = kt + 4;
                if (kn < kt1) { load_h(kn, 0, wh[0]); bq[1] = load_x(kn); }
                comp_h(4, wh[1], bq[0]);
                if (kn < kt1) bq[0] = bq[1];
            }
        }
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
        __syncthreads();
        const int row0 = blk * 128 + 4 * lane;
        const size_t slot = size_t(TOKPAD) * seg.n128;
        if (w == 0) {
            int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
            }
            if (nks == 1) {
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
            } else {
                st_cg4(seg.acc + split * slot + row0, v);
            }
        }
        if (nks > 1) {
            __syncthreads();
            if (tid == 0) *flag = (arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1)) ? 1u : 0u;
            __syncthreads();
            if (*flag && w == 0) {
                int* p0 = seg.acc + row0;
                int4 totv = ld_cg4(p0);
                for (int k = 1; k < nks; ++k) {
                    const int4 r = ld_cg4(p0 + k * slot);
                    totv.x += r.x; totv.y += r.y; totv.z += r.z; totv.w += r.w;
                }
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, totv);
                if (lane == 0) seg.cnt[blk] = 0;
            }
        }
        if (u + int(gridDim.x) < total) __syncthreads();
    }
}

// Warp-Partitioned-N non-atomic st_cg4 split-K decode for t5/t6 (128t, MB=4, <=128 regs, 4/8 KiB SMEM, 0 spills).
template <class Dec, int NT>
FQ_DEV void narrow_wn_fq10_body(const SegTab& segs, int nseg, int rows) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + 8 * NT * RSTR);
    const int tid = int(threadIdx.x), wr = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nt = rows < 8 * NT ? rows : 8 * NT;
    constexpr int WCH = Dec::WORDS / 4;
    const int total = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    for (int u = int(blockIdx.x); u < total; u += int(gridDim.x)) {
        int si = 0;
        while (si + 1 < nseg && u >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int lu = u - seg.unit0, nks = seg.nks, blk = lu / nks, ks = lu - blk * nks;
        const int kt0 = (ks * seg.kt) / nks, kt1 = ((ks + 1) * seg.kt) / nks;
        const int8_t* xp[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int slot = 8 * n + g;
            xp[n] = slot < nt ? seg.xq + size_t(seg.tok_in ? seg.tok_in[slot] : slot) * seg.ldx + 16 * t : fq_zero_x + 16 * t;
        }
        int acc[2][NT][4];
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < NT; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * WCH * 32 + lane;
        DecW3Global<Dec> ws[2];
        uint4 bq[2][NT];
        auto load_t = [&](int kt, DecW3Global<Dec>& dst, uint4 (&bx)[NT]) {
            dst.load(wp + size_t(kt) * WCH * 32, wr);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int sl = 8 * n + g;
                bx[n] = (sl < nt) ? ldg_b16(xp[n] + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto comp_t = [&](const DecW3Global<Dec>& src, const uint4 (&bx)[NT]) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                uint32_t a0[4], a1[4];
                src.decode(0, f, a0);
                src.decode(1, f, a1);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    mma_u8(acc[0][n], a0, f ? bx[n].z : bx[n].x, f ? bx[n].w : bx[n].y);
                    mma_u8(acc[1][n], a1, f ? bx[n].z : bx[n].x, f ? bx[n].w : bx[n].y);
                }
            }
        };
        if (kt0 < kt1) {
            load_t(kt0, ws[0], bq[0]);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += 2) {
                if (kt + 1 < kt1) load_t(kt + 1, ws[1], bq[1]);
                comp_t(ws[0], bq[0]);
                if (kt + 1 < kt1) {
                    if (kt + 2 < kt1) load_t(kt + 2, ws[0], bq[0]);
                    comp_t(ws[1], bq[1]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = 8 * n + 2 * t + c;
                if (col < nt) {
                    *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * wr) ^ rsw(col))) =
                        make_int4(acc[0][n][c], acc[0][n][2 + c], acc[1][n][c], acc[1][n][2 + c]);
                }
            }
        __syncthreads();
        const int row0 = blk * 128 + 4 * lane;
        const size_t slot = size_t(TOKPAD) * seg.n128;
        if (nks == 1) {
            EpiIn ei;
            epi_in<4>(ei, seg, row0, wr, nt, lane, 0);
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int n = wr + i * 4;
                if (n >= nt) break;
                const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
                epi_a8_rows_sb(seg, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int n = wr + i * 4;
                if (n >= nt) break;
                const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
                st_cg4(seg.acc + ks * slot + size_t(n) * seg.n128 + row0, v);
            }
            __syncthreads();
            if (tid == 0) *flag = (arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1)) ? 1u : 0u;
            __syncthreads();
            if (*flag) {
                EpiIn ei;
                epi_in<4>(ei, seg, row0, wr, nt, lane, 0);
#pragma unroll
                for (int i = 0; i < 2 * NT; ++i) {
                    const int n = wr + i * 4;
                    if (n >= nt) break;
                    int* p0 = seg.acc + size_t(n) * seg.n128 + row0;
                    int4 v = ld_cg4(p0);
                    for (int k = 1; k < nks; ++k) {
                        const int4 r = ld_cg4(p0 + k * slot);
                        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
                    }
                    epi_a8_rows_sb(seg, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
                }
                if (tid == 0) seg.cnt[blk] = 0;
            }
        }
        if (u + int(gridDim.x) < total) __syncthreads();
    }
}

// Local-SMEM M=1 fused rot_4096 and narrow_plain8 decode (256 threads, 20 KiB shared memory).
FQ_DEV void narrow_rot_plain8_m1_body(const Seg& seg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + 4096);
    __shared__ float s_amax, r_mx[8];
    __shared__ int s_sum, r_sum[8];
    rot_4096_8w_one(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* red = reinterpret_cast<int*>(tmp);
    unsigned* flag = reinterpret_cast<unsigned*>(red + NARROW_WARPS * RSTR);
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    const int end = seg.unit0 + seg.units;
    for (int u = dealt(seg.unit0, int(blockIdx.x), int(gridDim.x)); u < end; u += int(gridDim.x)) {
        const int lu = u - seg.unit0;
        const int ks = lu % seg.nks, blk = lu / seg.nks;
        const int kt0 = ks * seg.kts, kt1 = min(seg.kt, kt0 + seg.kts);
        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j) for (int r = 0; r < 4; ++r) acc[j][r] = 0;
        const int8_t* xp = s_xq + 16 * t;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * 16 * 32 + lane;
        auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
            const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
            }
        };
        auto load_x = [&](int kt) -> uint4 {
            return (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 b) {
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wh[REG(dj, f, i)];
                    mma_u8(acc[j0 + dj], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        };
        uint32_t wh[2][32];
        uint4 bq[2];
        if (kt0 + w < kt1) {
            load_h(kt0 + w, 0, wh[0]);
            bq[0] = load_x(kt0 + w);
#pragma unroll 1
            for (int kt = kt0 + w; kt < kt1; kt += NARROW_WARPS) {
                load_h(kt, 1, wh[1]);
                comp_h(0, wh[0], bq[0]);
                const int kn = kt + NARROW_WARPS;
                if (kn < kt1) { load_h(kn, 0, wh[0]); bq[1] = load_x(kn); }
                comp_h(4, wh[1], bq[0]);
                if (kn < kt1) bq[0] = bq[1];
            }
        }
        if (t == 0) {
            int* r0 = red + w * RSTR;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(r0 + ((16 * g + 4 * q) ^ rsw(0))) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
        __syncthreads();
        const int nks = seg.nks;
        const size_t at = size_t(blk) * 128 + 4 * lane, slot = size_t(TOKPAD) * seg.n128;
        if (w == 0) {
            const int4 v = plane_sum<NARROW_WARPS, RSTR>(red, 0, lane);
            if (nks == 1) {
                const int row0 = blk * 128 + 4 * lane;
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
            } else {
                st_cg4(seg.acc + ks * slot + at, v);
            }
        }
        if (nks > 1) {
            __syncthreads();
            if (tid == 0) *flag = arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1) ? 1u : 0u;
            __syncthreads();
            if (*flag && w == 0) {
                int* p0 = seg.acc + at;
                int4 v = ld_cg4(p0), q = ld_cg4(p0 + slot);
                for (int k = 2; k < nks; ++k) {
                    const int4 r = ld_cg4(p0 + k * slot);
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                    q = r;
                }
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                const int row0 = blk * 128 + 4 * lane;
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                if (lane == 0) seg.cnt[blk] = 0;
            }
        }
        __syncthreads();
    }
}

}  // namespace tf_fitq
