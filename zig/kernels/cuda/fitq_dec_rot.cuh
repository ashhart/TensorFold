// Local-SMEM fused rot_2048 and warp-partitioned-N Stream-K M=1 decode helpers.
#pragma once

namespace tf_fitq {

// Local-SMEM M=1 fused rot_2048 + Stream-K plain8_u1 (128t, MB=3, 10 KiB SMEM, 0 spills, 0 global xq write/read).
FQ_DEV void rot_sk_t8_u1_body(const SegTab& segs, int nseg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + 2048);
    __shared__ float s_amax, r_mx[4];
    __shared__ int s_sum, r_sum[4];
    rot_2048_4w_one<2048>(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(tmp);
    const int w = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    int tot = 0;
    for (int i = 0; i < nseg; ++i) tot += (segs.s[i].n128 >> 7) * segs.s[i].kt;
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
    while (si + 1 < nseg && t0 >= base + (segs.s[si].n128 >> 7) * segs.s[si].kt) {
        base += (segs.s[si].n128 >> 7) * segs.s[si].kt;
        ++si;
    }
    int cur = t0;
    while (cur < t1) {
        const Seg& seg = segs.s[si];
        const int nb = seg.n128 >> 7, kt_n = seg.kt;
        const int seg_end = base + nb * kt_n;
        const int end = t1 < seg_end ? t1 : seg_end;
        while (cur < end) {
            const int lt = cur - base;
            const int blk = lt / kt_n, it0 = blk * kt_n;
            const int a = lt - it0, b = kt_n < end - base - it0 ? kt_n : end - base - it0;
            const bool direct = (a == 0 && b == kt_n);
            int acc[FJ][4];
#pragma unroll
            for (int j = 0; j < FJ; ++j) for (int r = 0; r < 4; ++r) acc[j][r] = 0;
            const int8_t* xp = s_xq + 16 * t;
            const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * kt_n * 16 * 32 + lane;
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
            const int kt0 = a + w;
            if (kt0 < b) {
                load_h(kt0, 0, wh[0]);
                bq[0] = load_x(kt0);
#pragma unroll 1
                for (int kt = kt0; kt < b; kt += 4) {
                    load_h(kt, 1, wh[1]);
                    comp_h(0, wh[0], bq[0]);
                    const int kn = kt + 4;
                    if (kn < b) { load_h(kn, 0, wh[0]); bq[1] = load_x(kn); }
                    comp_h(4, wh[1], bq[0]);
                    if (kn < b) bq[0] = bq[1];
                }
            }
            if (t == 0) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                        make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
            }
            __syncthreads();
            if (w == 0) {
                int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                const int row0 = blk * 128 + 4 * lane;
                int* pa = seg.acc + row0;
                if (direct) {
                    const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                    epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                } else {
                    red_add(pa, v.x); red_add(pa + 1, v.y); red_add(pa + 2, v.z); red_add(pa + 3, v.w);
                    __syncwarp();
                    int done = 0;
                    if (lane == 0) {
                        const unsigned add = unsigned(b - a);
                        done = (arrive_acq_rel(seg.cnt + blk, add) + add == unsigned(kt_n)) ? 1 : 0;
                    }
                    if (__shfl_sync(0xffffffffu, done, 0)) {
                        const int4 totv = ld_cg4(pa);
                        st_cg4(pa, make_int4(0, 0, 0, 0));
                        const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                        epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, totv);
                        if (lane == 0) seg.cnt[blk] = 0;
                    }
                }
            }
            __syncthreads();
            cur = base + it0 + b;
        }
        base = seg_end;
        ++si;
    }
}

// Warp-Partitioned-N global weight slice (4 warps x 32 rows, 0 SMEM staging, 0 __syncthreads in K-loop).
template <class Dec> struct DecW3Global;

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct DecW3Global<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    using Dec = FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>;
    static constexpr int NF = (F_BITS == 2) ? 4 : (F_BITS == 3) ? 6 : 8;
    uint32_t wc[5];
    uint32_t wf[NF];

    FQ_DEV void load(const uint4* __restrict__ p, int wr) {
        static_assert(KS_C == 8, "DecW3Global requires KS_C == 8");
        const uint4 c = ldg_b16(p + wr * 32);
        const uint32_t pw = __ldg(reinterpret_cast<const uint32_t*>(p + ((wr + 3) & 3) * 32) + 3);
        wc[0] = pw; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        constexpr int C_CH = Dec::W_C / 4;
        if constexpr (F_BITS == 4) {
            const uint4 f0 = ldg_stream16(p + (C_CH + 2 * wr) * 32);
            const uint4 f1 = ldg_stream16(p + (C_CH + 2 * wr + 1) * 32);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
            wf[4] = f1.x; wf[5] = f1.y; wf[6] = f1.z; wf[7] = f1.w;
        } else if constexpr (F_BITS == 3) {
            const int bch = C_CH + ((3 * wr) >> 1);
            const uint4 f0 = ldg_b16(p + bch * 32);
            const uint4 f1 = ldg_b16(p + (bch + 1) * 32);
            if ((wr & 1) == 0) {
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w; wf[4] = f1.x; wf[5] = f1.y;
            } else {
                wf[0] = f0.z; wf[1] = f0.w; wf[2] = f1.x; wf[3] = f1.y; wf[4] = f1.z; wf[5] = f1.w;
            }
        } else {
            const uint4 f0 = ldg_stream16(p + (C_CH + wr) * 32);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
        }
    }

    FQ_DEV void decode(int dj, int f, uint32_t (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(dj, f, i);
            const int k_off = (tl + 1) >> 2;
            const int r8 = (tl + 1) & 3;
            uint32_t x = (r8 == 0) ? wc[k_off] : __byte_perm(wc[k_off + 1], wc[k_off], r8 == 1 ? 0x6543 : r8 == 2 ? 0x5432 : 0x4321);
            if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
            const uint32_t A = x * fq10_k0(tl & 3);
            uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) {
                c += (x * fq10_k1(tl & 3)) & 0x0F0F0F0Fu;
            } else if constexpr (N_NIBBLES == 4) {
                const uint32_t B = x * fq10_k1(tl & 3);
                c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            uint32_t fv;
            if constexpr (F_BITS == 2) {
                const uint32_t wfv = wf[tl >> 2];
                const int sh = tl & 3;
                fv = (sh == 0) ? (wfv & 0x03030303u) : ((wfv >> (2 * sh)) & 0x03030303u);
            } else if constexpr (F_BITS == 3) {
                const int gg = tl >> 3, sh = tl & 7;
                const uint32_t u0 = wf[3 * gg], u1 = wf[3 * gg + 1], u2 = wf[3 * gg + 2];
                if (sh == 0) fv = u0 & 0x07070707u;
                else if (sh == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (sh == 2) fv = u1 & 0x07070707u;
                else if (sh == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (sh == 4) fv = u2 & 0x07070707u;
                else if (sh == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (sh == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wfv = wf[tl >> 1];
                fv = (tl & 1) ? ((wfv >> 4) & 0x0F0F0F0Fu) : (wfv & 0x0F0F0F0Fu);
            }
            if constexpr (SC == 1) a[i] = c + DELTA * fv;
            else a[i] = SC * c + DELTA * fv;
        }
    }
};

// Local-SMEM M=1 fused rot (2048 or 128) and warp-partitioned-N Stream-K decode for t5/t6/fq6.
template <class Dec, int K_DIM, int ROT_IN = 2048>
FQ_DEV void rot_sk_fq10p_m1_body(const SegTab& segs, int nseg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + K_DIM);
    __shared__ float s_amax, r_mx[4];
    __shared__ int s_sum, r_sum[4];
    if constexpr (ROT_IN == 2048) {
        rot_2048_4w_one<K_DIM>(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    } else {
        static_assert(ROT_IN == 128, "rot_sk_fq10p_m1_body requires ROT_IN=2048 or 128");
        rot_128_4w_one<K_DIM>(in, isign, s_xq, &s_amax, &s_sum, r_mx, r_sum);
    }
    __syncthreads();
    int* sm = reinterpret_cast<int*>(tmp);
    const int wr = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    constexpr int WCH = Dec::WORDS / 4;
    int tot = 0;
    for (int i = 0; i < nseg; ++i) tot += (segs.s[i].n128 >> 7) * segs.s[i].kt;
    if (tot <= 0) return;
    const int ctas = int(gridDim.x), me = int(blockIdx.x);
    auto bnd = [&](int idx) {
        if (idx <= 0) return 0;
        if (idx >= ctas) return tot;
        return int((int64_t(idx) * tot) / ctas);
    };
    const int t0 = bnd(me), t1 = bnd(me + 1);
    if (t0 >= t1 || t0 >= tot) return;
    int si = 0, base = 0;
    while (si + 1 < nseg && t0 >= base + (segs.s[si].n128 >> 7) * segs.s[si].kt) {
        base += (segs.s[si].n128 >> 7) * segs.s[si].kt;
        ++si;
    }
    int cur = t0;
    while (cur < t1) {
        const Seg& seg = segs.s[si];
        const int nb = seg.n128 >> 7, kt_n = seg.kt;
        const int seg_end = base + nb * kt_n;
        const int end = t1 < seg_end ? t1 : seg_end;
        while (cur < end) {
            const int lt = cur - base;
            const int blk = lt / kt_n, it0 = blk * kt_n;
            const int a = lt - it0, b = kt_n < end - base - it0 ? kt_n : end - base - it0;
            const bool direct = (a == 0 && b == kt_n);
            int acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            const int8_t* xp = s_xq + 16 * t;
            const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * kt_n * WCH * 32 + lane;
            DecW3Global<Dec> ws[2];
            uint4 bq[2];
            auto load_t = [&](int kt, DecW3Global<Dec>& dst, uint4& bx) {
                dst.load(wp + size_t(kt) * WCH * 32, wr);
                bx = (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            };
            auto comp_t = [&](const DecW3Global<Dec>& src, uint4 bx) {
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    uint32_t a0[4], a1[4];
                    src.decode(0, f, a0);
                    src.decode(1, f, a1);
                    mma_u8(acc[0], a0, f ? bx.z : bx.x, f ? bx.w : bx.y);
                    mma_u8(acc[1], a1, f ? bx.z : bx.x, f ? bx.w : bx.y);
                }
            };
            if (a < b) {
                load_t(a, ws[0], bq[0]);
#pragma unroll 1
                for (int kt = a; kt < b; kt += 2) {
                    if (kt + 1 < b) load_t(kt + 1, ws[1], bq[1]);
                    comp_t(ws[0], bq[0]);
                    if (kt + 1 < b) {
                        if (kt + 2 < b) load_t(kt + 2, ws[0], bq[0]);
                        comp_t(ws[1], bq[1]);
                    }
                }
            }
            if (t == 0) {
                *reinterpret_cast<int4*>(sm + 16 * g + 4 * wr) = make_int4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
            }
            __syncthreads();
            if (wr == 0) {
                const int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
                const int row0 = blk * 128 + 4 * lane;
                int* pa = seg.acc + row0;
                if (direct) {
                    const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                    epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                } else {
                    red_add(pa, v.x); red_add(pa + 1, v.y); red_add(pa + 2, v.z); red_add(pa + 3, v.w);
                    __syncwarp();
                    int done = 0;
                    if (lane == 0) {
                        const unsigned add = unsigned(b - a);
                        done = (arrive_acq_rel(seg.cnt + blk, add) + add == unsigned(kt_n)) ? 1 : 0;
                    }
                    if (__shfl_sync(0xffffffffu, done, 0)) {
                        const int4 totv = ld_cg4(pa);
                        st_cg4(pa, make_int4(0, 0, 0, 0));
                        const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                        epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, totv);
                        if (lane == 0) seg.cnt[blk] = 0;
                    }
                }
            }
            cur = base + it0 + b;
            if (cur < t1) __syncthreads();
        }
        base = seg_end;
        ++si;
    }
}

}  // namespace tf_fitq
