#pragma once

// 512 x 128 exact BF16 tall GEMM (records layout): 16x1 waves (TM=2, TN=8), 32-bit offsets, adaptive band swizzle,
// b01/b23 double-buffered LDS reads, and explicit WMMA/LDS scheduling; <=192 VGPRs, 32 KiB LDS, 0 spills, 2 WG/CU.

#include "muse_glimmer/nvfp4_prefill_common.hpp"

namespace mg_pre {

template <class Fault>
__device__ __forceinline__ void gemm_bf16_tall_rec_body(const Args& a, u32x4 (*ws)[NK * 8 * 32]) {
    constexpr int BM = 512, TM = 2, TN = 8, RB = 128, KK = 32;

    int bx, by;
    if ((a.ldx & 2047) == 0 || a.k > 8192) band<1>(bx, by);
    else if (a.k <= 4096) band<4>(bx, by);
    else band<2>(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave;
    const int K = a.k;

    int si = 0;
#pragma unroll
    for (int q = 1; q < 4; ++q)
        if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
    si = __builtin_amdgcn_readfirstlane(si);
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    const int c = tid & 127;
    const int hk = (tid >> 7) & 1;
    const int part = tid >> 8;
    const int wcol = n0 - sg.n0 + c;
    const uint8_t* const wbase = sg.w;
    const uint32_t tile_stride = static_cast<uint32_t>(K / 256) * 2304u;
    uint32_t woff_w = static_cast<uint32_t>(
        static_cast<long long>(wcol >> 4) * tile_stride + (16 * hk + (wcol & 15)) * 16 + 8 * part);
    const int w_lds0 = (2 * part) * 256 + ((c >> 4) * 32) + 16 * hk + (c & 15);
    uint32_t sc_off0 = static_cast<uint32_t>(
        static_cast<long long>((n0 - sg.n0) >> 4) * tile_stride + 2048);
    const uint32_t sc_lane = static_cast<uint32_t>((lane & 15) * 8);

    const uint8_t* const xbase = a.x;
    uint32_t xoff[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = min(m0 + wm * 32 + 16 * i + (lane & 15), a.m - 1);
        xoff[i] = static_cast<uint32_t>(static_cast<long long>(r) * a.ldx * 2 + (KK / 2) * (lane >> 4));
    }

    u32x2 rw;
    auto wfetch_rel = [&](int rel) {
        const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
        const uint32_t wo = static_cast<uint32_t>(rel & 3) * 512u;
        rw = *reinterpret_cast<const u32x2*>((wbase + (rb + wo)) + woff_w);
    };
    auto scale_at = [&](int jb, int rel, int kk) -> float {
        const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
        const uint32_t grp = static_cast<uint32_t>((rel & 3) * 4 + kk);
        const uint32_t so = sc_off0 + rb + static_cast<uint32_t>(jb) * tile_stride + (grp >= 8u ? 128u : 0u) + (grp & 7u);
        return e4m3f((wbase + so)[sc_lane]);
    };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        wfetch_rel(0);
        ws[0][w_lds0] = dq8_bf16<true>(rw[0]);
        ws[0][w_lds0 + 256] = dq8_bf16<true>(rw[1]);
        lds_sync<Fault>();
        if (1 < steps) wfetch_rel(1);

        u32x4 rx[TM];
        auto xload_rel = [&](uint32_t byte_off) {
#pragma unroll
            for (int i = 0; i < TM; ++i) rx[i] = *reinterpret_cast<const u32x4*>((xbase + byte_off) + xoff[i]);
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
                xload_rel(static_cast<uint32_t>(rel * RB + kk * KK));
                if (has_next && kk == 0) ws[buf ^ 1][w_lds0] = dq8_bf16<true>(rw[0]);
                else if (has_next && kk == 1) ws[buf ^ 1][w_lds0 + 256] = dq8_bf16<true>(rw[1]);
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
                if (kk == 1 && has_w2) wfetch_rel(rel + 2);
            }
            round_acc();
            if (has_next) lds_sync<Fault>();
        };

        int s = 0;
#pragma nounroll
        for (; s + 4 <= steps - 2; s += 4) {
            run_step(0, 0, true, true);
            run_step(1, 1, true, true);
            run_step(2, 0, true, true);
            run_step(3, 1, true, true);
            xoff[0] += 4 * RB;
            xoff[1] += 4 * RB;
            woff_w += 2304u;
            sc_off0 += 2304u;
        }
#pragma nounroll
        for (int t = 0; s + t < steps; ++t) {
            const int st = s + t;
            run_step(t, st & 1, st + 1 < steps, st + 2 < steps);
        }
    }

    const int rbase = m0 + wm * 32 + 8 * (lane >> 4);
    const int col_base = n0 - sg.n0 + (lane & 15);
    const float s2 = sg.s2;
    if (a.y_f32) {
        float* const y = static_cast<float*>(sg.y) + col_base;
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
        uint16_t* const y = static_cast<uint16_t*>(sg.y) + col_base;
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

}  // namespace mg_pre
