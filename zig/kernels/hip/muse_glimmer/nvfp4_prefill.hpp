#pragma once

// Exact BF16 ModelOpt NVFP4 prompt GEMMs on gfx12 WMMA (8x1 256-row and 16x1 512-row tall tiles, <=192 VGPRs, 0 spills).

#include "muse_glimmer/nvfp4_prefill_common.hpp"
#include "muse_glimmer/nvfp4_prefill_tall.hpp"

namespace mg_pre {

// PAIR: seg[0] gate and seg[1] up of BN / 2 features a block, out = bf16(bf16(silu(g)) * u) with g and u the bf16
// products (ops/elementwise.hpp's tf_silu_mul on bf16 operands).
template <bool PAIR, bool REC, class Fault, int NW>
__device__ __forceinline__ void gemm_body(const Args& a, u32x4 (*ws)[NK * 8 * 32]) {
    static_assert(NW == 8 || NW == TALL);
    if constexpr (!PAIR && REC && NW == TALL) {
        gemm_bf16_tall_rec_body<Fault>(a, ws);
        return;
    }
    constexpr bool WHOLE = NW == 8;  // a thread unpacks both scale groups of its 32 K, or one of them
    constexpr int BM = 32 * NW, BAND = (WHOLE || PAIR) ? 4 : 1;
    constexpr int TM = 2, TN = 8;
    constexpr int E = 2, RB = 128, KK = 32;

    int bx, by;
    band<BAND>(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave;
    const int K = a.k;

    // constant-index selection keeps the descriptors out of scratch
    int si = 0;
    if constexpr (!PAIR) {
#pragma unroll
        for (int q = 1; q < 4; ++q)
            if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
        si = __builtin_amdgcn_readfirstlane(si);
    }
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    // Producer threads unpack unscaled e2m1 codes into conflict-free fragment-order LDS; consumers apply group scales.
    const int c = tid & 127;
    const int hk = WHOLE ? tid >> 7 : (tid >> 7) & 1;
    const int part = WHOLE ? 0 : tid >> 8;
    const Seg* wp = &sg;
    int wcol = n0 - sg.n0 + c;
    if constexpr (PAIR) {
        wp = c < 64 ? &a.seg[0] : &a.seg[1];
        wcol = n0 / 2 + (c & 63);
    }
    const uint8_t* wptr;
    if constexpr (REC) {
        const long long rec = static_cast<long long>(wcol >> 4) * (K / 256) * 2304;
        wptr = wp->w + rec + (16 * hk + (wcol & 15)) * 16;
    } else {
        wptr = wp->w + static_cast<long long>(wcol) * (K / 2) + hk * 16;
    }
    const int w_lds0 = REC
        ? (2 * part) * 256 + ((c >> 4) * 32) + 16 * hk + (c & 15)
        : (2 * hk + part) * 256 + ((c >> 4) * 32) + (c & 15);
    const int w_lds_step = REC ? 256 : 16;
    const int w_lds_hi = REC ? 512 : 256;

    // Consumer scale bases for this lane's column c16 = lane & 15 across jb = 0..TN-1.
    // For !PAIR && REC, keep the per-block offset uniform (SGPR) + 1 VGPR sc_lane so LICM does not hoist 8 VGPR pointers.
    const int c16 = lane & 15;
    const long long sc_stride = REC ? static_cast<long long>(K / 256) * 2304 : static_cast<long long>(K);
    const uint32_t sc_stride32 = static_cast<uint32_t>(sc_stride);
    const uint32_t sc_lane = static_cast<uint32_t>(c16 * 8);
    uint32_t sc_off0 = 0;
    const uint8_t* sc_base0 = nullptr;
    const uint8_t* sc_base1 = nullptr;
    if constexpr (PAIR) {
        if constexpr (REC) {
            const long long off = static_cast<long long>((n0 / 2) >> 4) * sc_stride + 2048 + c16 * 8;
            sc_base0 = a.seg[0].w + off;
            sc_base1 = a.seg[1].w + off;
        } else {
            const long long off = static_cast<long long>(n0 / 2 + c16) * (K / 16);
            sc_base0 = a.seg[0].s + off;
            sc_base1 = a.seg[1].s + off;
        }
    } else {
        if constexpr (REC) {
            sc_off0 = static_cast<uint32_t>(static_cast<long long>((n0 - sg.n0) >> 4) * sc_stride32 + 2048);
        } else {
            sc_base0 = sg.s + static_cast<long long>(n0 - sg.n0 + c16) * (K / 16);
        }
    }
    auto scale_at = [&](int jb, int rel, int kk) -> float {
        if constexpr (!PAIR && REC) {
            const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
            const uint32_t grp = static_cast<uint32_t>((rel & 3) * 4 + kk);
            const uint32_t so = sc_off0 + rb + static_cast<uint32_t>(jb) * sc_stride32 + (grp >= 8u ? 128u : 0u) + (grp & 7u);
            return e4m3f((sg.w + so)[sc_lane]);
        } else {
            const uint8_t* base = (PAIR && jb >= TN / 2) ? sc_base1 : sc_base0;
            const int j = (PAIR && jb >= TN / 2) ? (jb - TN / 2) : jb;
            if constexpr (REC) {
                const long long rb = static_cast<long long>(rel >> 2) * 2304;
                const int grp = (rel & 3) * 4 + kk;
                return e4m3f(base[rb + static_cast<long long>(j) * sc_stride + ((grp >= 8) ? 128 : 0) + (grp & 7)]);
            } else {
                return e4m3f(base[static_cast<long long>(j) * sc_stride + rel * 4 + kk]);
            }
        }
    };

    const uint8_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = m0 + wm * (TM * 16) + 16 * i + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx * E + (KK / 2) * (lane >> 4);
    }
    const bool any_live = (m0 + wm * (TM * 16)) < a.m;

    using RW = typename Codes<WHOLE>::type;
    RW rw;
    auto wfetch_rel = [&](int rel) {
        if constexpr (REC) {
            const long long rb = static_cast<long long>(rel >> 2) * 2304;
            rw = *reinterpret_cast<const RW*>(wptr + rb + (rel & 3) * 512 + 8 * part);
        } else {
            rw = *reinterpret_cast<const RW*>(wptr + static_cast<long long>(rel) * 32 + 8 * part);
        }
    };
    auto stash_w = [&](int buf, int idx, unsigned word) { ws[buf][idx] = dq8_bf16<REC>(word); };
    auto stash_hi = [&](int buf, int h) {
        if constexpr (WHOLE) stash_w(buf, w_lds0 + w_lds_hi + w_lds_step * h, rw[2 + h]);
    };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        wfetch_rel(0);
        stash_w(0, w_lds0, rw[0]);
        stash_w(0, w_lds0 + w_lds_step, rw[1]);
        stash_hi(0, 0);
        stash_hi(0, 1);
        lds_sync<Fault>();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            u32x4 rx[TM];
            auto xload_rel = [&](int byte_off) {
#pragma unroll
                for (int i = 0; i < TM; ++i) rx[i] = *reinterpret_cast<const u32x4*>(xrow[i] + byte_off);
            };

            auto round_acc = [&]() {
                if constexpr (!Fault::fp32_sums) {
#pragma unroll
                    for (int i = 0; i < TM; ++i)
#pragma unroll
                        for (int j = 0; j < TN; ++j)
#pragma unroll
                            for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
                }
            };

            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    xload_rel(rel * RB + kk * KK);
                    if (has_next) {
                        if (kk == 0) stash_w(buf ^ 1, w_lds0, rw[0]);
                        else if (kk == 1) stash_w(buf ^ 1, w_lds0 + w_lds_step, rw[1]);
                        else if (kk == 2) stash_hi(buf ^ 1, 0);
                        else if (kk == 3) stash_hi(buf ^ 1, 1);
                    }
                    if (kk == (WHOLE ? 3 : 1) && has_w2) wfetch_rel(rel + 2);
#pragma unroll
                    for (int jb = 0; jb < TN; ++jb) {
                        bf16x8 bv = __builtin_bit_cast(bf16x8, ws[buf][kk * 256 + jb * 32 + lane]);
                        const float sc = scale_at(jb, rel, kk);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            const bf16x8 av = __builtin_bit_cast(bf16x8, rx[i]);
                            const f32x8 zero = {};
                            asm volatile("" : "+v"(bv) : "v"(sc));
                            const f32x8 p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, zero);
#pragma unroll
                            for (int e = 0; e < 8; ++e) acc[i][jb][e] = fmaf(p[e], sc, acc[i][jb][e]);
                            asm volatile("" : "+v"(acc[i][jb]));
                        }
                    }
                }
                round_acc();
                if (has_next) lds_sync<Fault>();
            };

            int s = 0;
            for (; s + 4 <= steps - 2; s += 4) {
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
                run_step(2, 0, true, true);
                run_step(3, 1, true, true);
#pragma unroll
                for (int i = 0; i < TM; ++i) xrow[i] += 4 * RB;
                if constexpr (REC) {
                    wptr += 2304;
                    if constexpr (!PAIR) sc_off0 += 2304u;
                    else {
                        sc_base0 += 2304;
                        sc_base1 += 2304;
                    }
                } else {
                    wptr += 128;
                    sc_base0 += 16;
                    if constexpr (PAIR) sc_base1 += 16;
                }
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    xload_rel(t * RB + kk * KK);
#pragma unroll
                    for (int jb = 0; jb < TN; ++jb) {
                        bf16x8 bv = __builtin_bit_cast(bf16x8, ws[buf][kk * 256 + jb * 32 + lane]);
                        const float sc = scale_at(jb, t, kk);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            const bf16x8 av = __builtin_bit_cast(bf16x8, rx[i]);
                            const f32x8 zero = {};
                            asm volatile("" : "+v"(bv) : "v"(sc));
                            const f32x8 p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, zero);
#pragma unroll
                            for (int e = 0; e < 8; ++e) acc[i][jb][e] = fmaf(p[e], sc, acc[i][jb][e]);
                            asm volatile("" : "+v"(acc[i][jb]));
                        }
                    }
                }
                round_acc();
                if (hn) {
                    stash_w(buf ^ 1, w_lds0, rw[0]);
                    stash_w(buf ^ 1, w_lds0 + w_lds_step, rw[1]);
                    stash_hi(buf ^ 1, 0);
                    stash_hi(buf ^ 1, 1);
                    if (hw2) wfetch_rel(t + 2);
                    lds_sync<Fault>();
                }
            }
        } else {
            int s = 0;
            for (; s + 4 <= steps - 2; s += 4) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    stash_w((u & 1) ^ 1, w_lds0, rw[0]);
                    stash_w((u & 1) ^ 1, w_lds0 + w_lds_step, rw[1]);
                    stash_hi((u & 1) ^ 1, 0);
                    stash_hi((u & 1) ^ 1, 1);
                    wfetch_rel(u + 2);
                    lds_sync<Fault>();
                }
                if constexpr (REC) {
                    wptr += 2304;
                } else {
                    wptr += 128;
                }
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                if (hn) {
                    stash_w(buf ^ 1, w_lds0, rw[0]);
                    stash_w(buf ^ 1, w_lds0 + w_lds_step, rw[1]);
                    stash_hi(buf ^ 1, 0);
                    stash_hi(buf ^ 1, 1);
                    if (hw2) wfetch_rel(t + 2);
                    lds_sync<Fault>();
                }
            }
            return;
        }
    }

    if (!any_live) return;

    const int rbase = m0 + wm * (TM * 16) + 8 * (lane >> 4);
    if constexpr (PAIR) {
        uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
        constexpr int HTN = TN / 2;
        const float fg = a.seg[0].s2, fu = a.seg[1].s2;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + 16 * i + e;
                if (row >= a.m) continue;
#pragma unroll
                for (int j = 0; j < HTN; ++j) {
                    const int f = n0 / 2 + 16 * j + (lane & 15);
                    float g = acc[i][j][e] * fg, u = acc[i][j + HTN][e] * fu;
                    if constexpr (Fault::round_gu) g = bf2f(f2bf(g)), u = bf2f(f2bf(u));
                    y[static_cast<long long>(row) * a.seg[0].ldy + f] = f2bf(bf2f(f2bf(silu(g))) * u);
                }
            }
    } else {
        const float s2 = sg.s2;
        const int col_base = n0 - sg.n0 + (lane & 15);
        if (a.y_f32) {
            float* y = static_cast<float*>(sg.y) + col_base;
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    float* yr = y + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        float v = acc[i][j][e] * s2;
                        if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                        yr[16 * j] = v;
                    }
                }
        } else {
            uint16_t* y = static_cast<uint16_t*>(sg.y) + col_base;
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    uint16_t* yr = y + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        float v = acc[i][j][e] * s2;
                        if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                        yr[16 * j] = f2bf(v);
                    }
                }
        }
    }
}

template <bool PAIR, class Fault = Exact, int NW = 8>
__device__ __forceinline__ void gemm(const Args& a) {
    __shared__ __attribute__((aligned(16))) u32x4 ws[2][NK * 8 * 32];
    if (a.rec) gemm_body<PAIR, true, Fault, NW>(a, ws);
    else gemm_body<PAIR, false, Fault, NW>(a, ws);
}

}  // namespace mg_pre
