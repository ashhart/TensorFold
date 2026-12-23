// FITQ split-trellis V=4 u4 tensor paths: grouped MoE (1..3 rows via ones column) and zero-sum u4v (1..8 rows).
#pragma once
#include "common/fitq_mma.cuh"
#include "fitq_codes.cuh"

namespace tf_fitq {

// u4 x u4 IMMA m16n8k64: A nibble i of register (row, half) = k 8 t + i (+ 32), B the same k for column g.
FQ_DEV void mma_u4(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    tf_fitq_mma::mma_u4(d, a, b0, b1);
}

// A lane's role in the B columns for 1..3 rows (col 2r/2r+1 = token r lo/hi nibble; col 6 = ones; col 7 = empty).
struct U4Lane {
    const int8_t* xp;
    uint32_t sh, keep, ones;
    FQ_DEV U4Lane(const Seg& s, int nt, int lane, int r0 = 0) {
        const int g = lane >> 2, t = lane & 3, r = g >> 1, slot = r0 + r;
        xp = r < nt ? s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t : fq_zero_x + 16 * t;
        sh = (g & 1) ? 4u : 0u;
        keep = r < nt ? 0xFFFFFFFFu : 0u;
        ones = g == 6 ? 0x11111111u : 0u;
    }
};

// Piece sums into columns < nt of warp plane red: acc[j][2h] + 16 acc[j][2h+1] - 128 * col 6 (lane 4g+3).
FQ_DEV void u4_store(const int (&acc)[FJ][4], int* red, int nt, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        int v[2][2];
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * q + jj;
                const int o = __shfl_sync(0xffffffffu, acc[j][2 * h], (lane & ~3) | 3);
                v[jj][h] = acc[j][2 * h] + (acc[j][2 * h + 1] << 4) - (o << 7);
            }
        if (t < nt) *reinterpret_cast<int4*>(red + t * RSTR + ((16 * g + 4 * q) ^ rsw(t))) = make_int4(v[0][0], v[0][1], v[1][0], v[1][1]);
    }
}

// Value-sum policy for _4v / _8v dense decode instances: Vs carries row value sums, NoVs carries none.
struct NoVs { static constexpr bool on = false; };
struct Vs { static constexpr bool on = true; const int* vsum; };
struct NoVsTab { FQ_DEV NoVs at(int) const { return {}; } };
struct VsTab {
    const int* vs[SEG_TAB];
    FQ_DEV Vs at(int i) const { return {vs[i]}; }
};

// FITQ split-trellis V=4 u4 path for grouped MoE (1..3 token rows via column 6 = ones, no vsum).
template <class D, class = void> struct Fq10U4Of { static constexpr bool v = false; };
template <class D> struct Fq10U4Of<D, decltype(void(D::FQ10_U4))> { static constexpr bool v = D::FQ10_U4; };
template <class Dec> __host__ __device__ constexpr bool dec_fq10_u4() { return Fq10U4Of<Dec>::v; }
template <class Dec> __host__ __device__ constexpr bool dec_fq10_u4_twoacc() {
    if constexpr (!dec_fq10_u4<Dec>()) return false;
    else return !(Dec::S == 1 && (Dec::FB == 0 || (Dec::FB == 1 && Dec::D == 8) || (Dec::FB == 2 && Dec::D == 4)));
}

template <class Dec, class Accs>
FQ_DEV void u4_fq10_tile_x(int (&acc)[FJ][4], Accs& accs, const uint32_t (&w)[Dec::WORDS], const U4Lane& l, const uint4 x) {
    constexpr bool PACK_Q3 = (Dec::NIB == 3) && (Dec::FB == 2 && Dec::S == 1 && Dec::D == 4);
    constexpr bool SINGLE_ACC = (Dec::S == 1 && (Dec::FB == 0 || (Dec::FB == 1 && Dec::D == 8) || (Dec::FB == 2 && Dec::D == 4)));
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w};
    uint32_t bd[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = ((xs[i] ^ 0x80808080u) >> l.sh) & 0x0F0F0F0Fu;
        bd[i] = ((v * 0x11u) & l.keep) | l.ones;
    }
#pragma unroll
    for (int j = 0; j < FJ; ++j) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int t00 = (2 * j) * 4 + (2 * f),     t10 = (2 * j + 1) * 4 + (2 * f);
            const int t01 = (2 * j) * 4 + (2 * f + 1), t11 = (2 * j + 1) * 4 + (2 * f + 1);
            const uint32_t x00 = Dec::win_c(w, (t00 + 1) * Dec::KSC);
            const uint32_t x10 = Dec::win_c(w, (t10 + 1) * Dec::KSC);
            const uint32_t x01 = Dec::win_c(w, (t01 + 1) * Dec::KSC);
            const uint32_t x11 = Dec::win_c(w, (t11 + 1) * Dec::KSC);
            const uint32_t aA[4] = {x00 * fq10_k0(t00 & 3), x10 * fq10_k0(t10 & 3),
                                    x01 * fq10_k0(t01 & 3), x11 * fq10_k0(t11 & 3)};
            mma_u4(acc[j], aA, bd[2 * f], bd[2 * f + 1]);
            if constexpr (Dec::NIB == 3) {
                uint32_t aB[4] = {x00 * fq10_k1(t00 & 3), x10 * fq10_k1(t10 & 3),
                                  x01 * fq10_k1(t01 & 3), x11 * fq10_k1(t11 & 3)};
                if constexpr (PACK_Q3) {
                    aB[0] = (aB[0] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t00);
                    aB[1] = (aB[1] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t10);
                    aB[2] = (aB[2] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t01);
                    aB[3] = (aB[3] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t11);
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) aB[q] &= 0x0F0F0F0Fu;
                }
                mma_u4(acc[j], aB, bd[2 * f], bd[2 * f + 1]);
            } else if constexpr (Dec::NIB == 4) {
                const uint32_t aB[4] = {x00 * fq10_k1(t00 & 3), x10 * fq10_k1(t10 & 3),
                                        x01 * fq10_k1(t01 & 3), x11 * fq10_k1(t11 & 3)};
                mma_u4(acc[j], aB, bd[2 * f], bd[2 * f + 1]);
            }
            if constexpr (Dec::FB > 0 && !PACK_Q3) {
                if constexpr (SINGLE_ACC) {
                    const uint32_t aF[4] = {Dec::fine_single_u4(w, t00), Dec::fine_single_u4(w, t10),
                                            Dec::fine_single_u4(w, t01), Dec::fine_single_u4(w, t11)};
                    mma_u4(acc[j], aF, bd[2 * f], bd[2 * f + 1]);
                } else {
                    const uint32_t aF[4] = {Dec::fine_raw(w, t00), Dec::fine_raw(w, t10),
                                            Dec::fine_raw(w, t01), Dec::fine_raw(w, t11)};
                    mma_u4(accs[j], aF, bd[2 * f], bd[2 * f + 1]);
                }
            }
        }
    }
}

template <class Dec>
FQ_DEV void u4_fq10_fold(int (&acc)[FJ][4], const int (&accs)[FJ][4]) {
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = int(Dec::S) * acc[j][q] + int(Dec::D) * accs[j][q];
}

// FITQ split-trellis V=4 zero-sum u4v (NT4 in {1, 2}): 1..4 rows (t3p5/t4/t5/t6) and 5..8 rows (t3p5/t4).
template <class D, class = void> struct Fq10U4vOf { static constexpr int v = 0; };
template <class D> struct Fq10U4vOf<D, decltype(void(D::FQ10_NT4))> { static constexpr int v = D::FQ10_NT4; };
template <class Dec> __host__ __device__ constexpr int dec_fq10_nt4() { return Fq10U4vOf<Dec>::v; }

template <class Dec, int NT4, bool RING2 = true>
FQ_DEV void row_warp_fq10_u4v(const Seg& s, int nt, int blk, int kt0, int kt1, int kstep, int lane, int* red,
                              const int* vsum, int r0 = 0) {
    constexpr int W = Dec::WORDS, WCH = W / 4;
    constexpr bool PACK_Q3 = (Dec::NIB == 3) && (Dec::FB == 2 && Dec::S == 1 && Dec::D == 4);
    constexpr bool SINGLE_ACC = (Dec::S == 1 && (Dec::FB == 0 || (Dec::FB == 1 && Dec::D == 8) || (Dec::FB == 2 && Dec::D == 4)));

    const int g = lane >> 2, t = lane & 3;
    const uint32_t sh = (g & 1) ? 4u : 0u;
    const int8_t* xp[NT4];
    uint32_t keep[NT4];
#pragma unroll
    for (int m = 0; m < NT4; ++m) {
        const int slot = 4 * m + (g >> 1);
        const int row = r0 + slot;
        xp[m] = (slot < nt) ? (s.xq + size_t(s.tok_in ? s.tok_in[row] : row) * s.ldx + 16 * t) : (fq_zero_x + 16 * t);
        keep[m] = (slot < nt) ? 0xFFFFFFFFu : 0u;
    }

    int acc_c[FJ][NT4][4];
    int acc_f[FJ][SINGLE_ACC ? 1 : NT4][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int m = 0; m < NT4; ++m)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc_c[j][m][q] = 0;
                if constexpr (!SINGLE_ACC) acc_f[j][m][q] = 0;
            }

    const size_t trow = size_t(blk) * s.kt;
    auto ld = [&](int kt, uint32_t (&w)[W], uint4 (&x)[NT4]) {
        const uint4* p = reinterpret_cast<const uint4*>(s.w) + (trow + kt) * WCH * 32 + lane;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(p + c * 32);
            w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w;
        }
#pragma unroll
        for (int m = 0; m < NT4; ++m) x[m] = ldg_b16(xp[m] + kt * KSPAN);
    };
    auto comp = [&](const uint32_t (&w)[W], const uint4 (&x)[NT4]) {
        uint32_t bd[NT4][4];
#pragma unroll
        for (int m = 0; m < NT4; ++m) {
            const uint32_t xs[4] = {x[m].x, x[m].y, x[m].z, x[m].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = ((xs[i] ^ 0x80808080u) >> sh) & 0x0F0F0F0Fu;
                bd[m][i] = (v * 0x11u) & keep[m];
            }
        }
#pragma unroll
        for (int j = 0; j < FJ; ++j) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int t00 = (2 * j) * 4 + (2 * f),     t10 = (2 * j + 1) * 4 + (2 * f);
                const int t01 = (2 * j) * 4 + (2 * f + 1), t11 = (2 * j + 1) * 4 + (2 * f + 1);
                const uint32_t x00 = Dec::win_c(w, (t00 + 1) * Dec::KSC);
                const uint32_t x10 = Dec::win_c(w, (t10 + 1) * Dec::KSC);
                const uint32_t x01 = Dec::win_c(w, (t01 + 1) * Dec::KSC);
                const uint32_t x11 = Dec::win_c(w, (t11 + 1) * Dec::KSC);
                const uint32_t aA[4] = {x00 * fq10_k0(t00 & 3), x10 * fq10_k0(t10 & 3),
                                        x01 * fq10_k0(t01 & 3), x11 * fq10_k0(t11 & 3)};
#pragma unroll
                for (int m = 0; m < NT4; ++m) mma_u4(acc_c[j][m], aA, bd[m][2 * f], bd[m][2 * f + 1]);
                if constexpr (Dec::NIB == 3) {
                    uint32_t aB[4] = {x00 * fq10_k1(t00 & 3), x10 * fq10_k1(t10 & 3),
                                      x01 * fq10_k1(t01 & 3), x11 * fq10_k1(t11 & 3)};
                    if constexpr (PACK_Q3) {
                        aB[0] = (aB[0] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t00);
                        aB[1] = (aB[1] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t10);
                        aB[2] = (aB[2] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t01);
                        aB[3] = (aB[3] & 0x0F0F0F0Fu) | Dec::fine_single_u4(w, t11);
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q) aB[q] &= 0x0F0F0F0Fu;
                    }
#pragma unroll
                    for (int m = 0; m < NT4; ++m) mma_u4(acc_c[j][m], aB, bd[m][2 * f], bd[m][2 * f + 1]);
                } else if constexpr (Dec::NIB == 4) {
                    const uint32_t aB[4] = {x00 * fq10_k1(t00 & 3), x10 * fq10_k1(t10 & 3),
                                            x01 * fq10_k1(t01 & 3), x11 * fq10_k1(t11 & 3)};
#pragma unroll
                    for (int m = 0; m < NT4; ++m) mma_u4(acc_c[j][m], aB, bd[m][2 * f], bd[m][2 * f + 1]);
                }
                if constexpr (Dec::FB > 0 && !PACK_Q3) {
                    if constexpr (SINGLE_ACC) {
                        uint32_t aF[4] = {Dec::fine_single_u4(w, t00), Dec::fine_single_u4(w, t10),
                                          Dec::fine_single_u4(w, t01), Dec::fine_single_u4(w, t11)};
#pragma unroll
                        for (int m = 0; m < NT4; ++m) mma_u4(acc_c[j][m], aF, bd[m][2 * f], bd[m][2 * f + 1]);
                    } else {
                        uint32_t aF[4] = {Dec::fine_raw(w, t00), Dec::fine_raw(w, t10),
                                          Dec::fine_raw(w, t01), Dec::fine_raw(w, t11)};
#pragma unroll
                        for (int m = 0; m < NT4; ++m) mma_u4(acc_f[j][m], aF, bd[m][2 * f], bd[m][2 * f + 1]);
                    }
                }
            }
        }
    };

    if constexpr (RING2) {
        uint32_t wd[2][W]; uint4 xd[2][NT4];
        if (kt0 < kt1) ld(kt0, wd[0], xd[0]);
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += 2 * kstep) {
            const int k2 = kt + kstep;
            if (k2 < kt1) ld(k2, wd[1], xd[1]);
            comp(wd[0], xd[0]);
            if (k2 < kt1) {
                if (k2 + kstep < kt1) ld(k2 + kstep, wd[0], xd[0]);
                comp(wd[1], xd[1]);
            }
        }
    } else {
        uint32_t w[W]; uint4 x[NT4];
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += kstep) {
            ld(kt, w, x);
            comp(w, x);
        }
    }

    const int* vrow = (kt0 == 0 && kt0 < kt1 && vsum) ? (vsum + blk * 128 + 16 * g) : nullptr;
#pragma unroll
    for (int m = 0; m < NT4; ++m) {
        const int tok = 4 * m + t;
        if (tok < nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int4 c = make_int4(0, 0, 0, 0);
                if (vrow) c = reinterpret_cast<const int4*>(vrow)[q];
                int v[2][2];
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * q + jj;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int lo = acc_c[j][m][2 * h], hi = acc_c[j][m][2 * h + 1];
                        if constexpr (!SINGLE_ACC) {
                            lo = int(Dec::S) * lo + int(Dec::D) * acc_f[j][m][2 * h];
                            hi = int(Dec::S) * hi + int(Dec::D) * acc_f[j][m][2 * h + 1];
                        }
                        v[jj][h] = lo + (hi << 4);
                    }
                }
                *reinterpret_cast<int4*>(red + tok * RSTR + ((16 * g + 4 * q) ^ rsw(tok))) =
                    make_int4(v[0][0] - (c.x << 7), v[0][1] - (c.y << 7), v[1][0] - (c.z << 7), v[1][1] - (c.w << 7));
            }
        }
    }
}

}  // namespace tf_fitq
