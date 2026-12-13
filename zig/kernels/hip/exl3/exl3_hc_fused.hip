// Fused 2-WG/CU 4-stream HC GEMMs (single-pass 64x256x32 down+inject, 64x128x32 up+mix+rot) and EXL3 prologues.

#include "exl3/exl3_m24_common.hpp"
#include "exl3/exl3_hc_helpers.hpp"
#include "exl3/exl3_hc_w12.hpp"
#include "exl3/exl3_hc_w12p.hpp"
#include "exl3/exl3_hc_frag.hpp"
#include "exl3/exl3_hc_i8.hpp"
#include "exl3/exl3_moe_router.hpp"
#include "exl3/exl3_prologues.hpp"
#include "exl3/exl3_plain_wmma_w12.hpp"

namespace {

// Fused HC down: WideN=false (64x128x32 dbl-buf, M<4K CU fill) or WideN=true (64x256x32 sgl-buf, M>=4K 1x h DRAM).
template <bool F16W, bool WideN>
__device__ __forceinline__ void hc_down_gates_body(const Exl3HcDownArgs& a) {
    constexpr int BN = WideN ? kHcDownWideBN : kHcDownBN;
    constexpr int TN = WideN ? kHcDownWideTN : kHcDownTN;
    constexpr int WQ = WideN ? 4 : 2;
    constexpr int NBUF = WideN ? 1 : 2;

    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * BN;
    const int m0 = a.m0 + by * kHcDownBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kHcDownBM, rows_end - m0);
    if (cnt <= 0 || n0 >= a.low) return;

    // Both configs stay <= 32 KiB LDS (WideN=true: 26,240 B; WideN=false: 32,000 B) for 2 WGs/CU (16 waves/CU).
    __shared__ __attribute__((aligned(16))) uint16_t xs[NBUF][kHcDownBM * kHcDownLd];
    __shared__ __attribute__((aligned(16))) uint16_t ws[NBUF][BN * kHcDownLd];
    __shared__ __attribute__((aligned(16))) uint16_t ws_inj[NBUF][kHcDownMaxInj * kHcDownLd];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const bool do_norm = (a.part_sq != nullptr);
    const bool do_inj = (a.inject != nullptr) && (bx == static_cast<int>(gridDim.x) - 1);
    const int W = a.streams * a.hidden;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : W);
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden));
    const int steps_per_s = a.hidden / kHcDownBK;

    const int r0 = tid >> 2, c8 = tid & 3;
    const long long xrow = static_cast<long long>(m0 + min(r0, cnt - 1)) * h_rs;
    const u32x4* wsrc[WQ];
#pragma unroll
    for (int q = 0; q < WQ; ++q) {
        const int wr_i = min(n0 + r0 + 64 * q, a.low - 1);
        wsrc[q] = reinterpret_cast<const u32x4*>(a.w + static_cast<long long>(wr_i) * W) + c8;
    }
    const bool inj_load = do_inj && (r0 < kHcDownMaxInj);
    const int inj_row = a.low + min(r0, a.streams - 1);
    const u32x4* wsrc_inj = reinterpret_cast<const u32x4*>(a.w + static_cast<long long>(inj_row) * W) + c8;

    f32x8 acc[kHcDownTM][TN];
#pragma unroll
    for (int i = 0; i < kHcDownTM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};
    f32x8 inj_acc[kHcDownTM] = {f32x8{}, f32x8{}};

    for (int st = 0; st < a.streams; ++st) {
        float rv = 1.f;
        if (do_norm && r0 < cnt) {
            const long long grow = m0 + r0;
            rv = compute_rinv(a.part_sq, grow, st, a.streams, a.nb_h, a.hidden, a.eps);
            if (bx == 0 && c8 == 0 && a.rinv_out != nullptr) a.rinv_out[grow * a.streams + st] = rv;
        }

        const int col_st = st * a.hidden;
        const int st_vec = st * steps_per_s * 4;
        const uint16_t* h_st = uniform_ptr(static_cast<const uint16_t*>(a.h) + static_cast<long long>(st) * h_ss);
        const u32x4* xsrc = reinterpret_cast<const u32x4*>(h_st + xrow) + c8;
        u32x4 rx, rw[WQ], rwi = u32x4{0, 0, 0, 0};
        f32x4 sc0 = f32x4{1.f, 1.f, 1.f, 1.f}, sc1 = f32x4{1.f, 1.f, 1.f, 1.f};

        auto fetch = [&](int step) {
            const int soff = step * 4;
            const int voff = st_vec + soff;
            rx = *gl(xsrc + soff);
#pragma unroll
            for (int q = 0; q < WQ; ++q) rw[q] = *gl(wsrc[q] + voff);
            if (inj_load) rwi = *gl(wsrc_inj + voff);
            if (do_norm) {
                const int col = col_st + step * kHcDownBK + c8 * 8;
                sc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col));
                sc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col + 4));
            }
        };
        auto stash = [&](int buf) {
            *reinterpret_cast<u32x4*>(xs[buf] + r0 * kHcDownLd + c8 * 8) =
                cvt_raw8_to_w<F16W>(rx, a.kind, rv, sc0, sc1, do_norm);
#pragma unroll
            for (int q = 0; q < WQ; ++q) *reinterpret_cast<u32x4*>(ws[buf] + (r0 + 64 * q) * kHcDownLd + c8 * 8) = rw[q];
            if (inj_load) *reinterpret_cast<u32x4*>(ws_inj[buf] + r0 * kHcDownLd + c8 * 8) = rwi;
        };

        fetch(0);
        if (st > 0) hc_lds_sync();
        stash(0);
        hc_lds_sync();
        for (int step = 0; step < steps_per_s; ++step) {
            const int buf = WideN ? 0 : (step & 1);
            if (step + 1 < steps_per_s) fetch(step + 1);
            mma_pad32_down_step<F16W, TN>(xs[buf], ws[buf], ws_inj[buf], wr, wc, lane, do_inj, a.streams, acc, inj_acc);
            if (step + 1 < steps_per_s) {
                if constexpr (WideN) hc_lds_sync();
                stash(WideN ? 0 : (buf ^ 1));
                hc_lds_sync();
            }
        }
    }

    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    // Compile-time indexing keeps acc in VGPRs; F16W stores bf16-rounded act in fp16 bits (zero cvt in up).
    auto emit_low = [&](int i_idx, int col, f32x8 frag) {
        if (col >= a.low) return;
        const float vals[8] = {frag[0], frag[1], frag[2], frag[3], frag[4], frag[5], frag[6], frag[7]};
        const int rbase = wr * 32 + 16 * i_idx + 8 * h;
        if (a.kind == 2) {
            if constexpr (F16W) {
                __half* dst = static_cast<__half*>(a.act);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = rbase + e;
                    if (rloc < cnt) {
                        const float v = bf16_round_fast(bf16_round_fast(vals[e]) * inv_s);
                        dst[static_cast<long long>(m0 + rloc) * a.low + col] =
                            __float2half_rn(bf16_round_fast(fast_silu(v)));
                    }
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(a.act);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = rbase + e;
                    if (rloc < cnt) {
                        const float v = bf16_round_fast(bf16_round_fast(vals[e]) * inv_s);
                        dst[static_cast<long long>(m0 + rloc) * a.low + col] =
                            static_cast<uint16_t>(bf16_rne(fast_silu(v)));
                    }
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                if (rloc < cnt) {
                    const float v = rounded(rounded(vals[e], a.kind) * inv_s, a.kind);
                    store(a.act, a.kind, static_cast<long long>(m0 + rloc) * a.low + col, fast_silu(v));
                }
            }
        }
    };
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int col = n0 + wc * (16 * TN) + 16 * j + c;
#pragma unroll
        for (int i = 0; i < kHcDownTM; ++i) emit_low(i, col, acc[i][j]);
    }
    if (do_inj && wc == 0 && c < a.streams) {
#pragma unroll
        for (int i = 0; i < kHcDownTM; ++i) {
            const float vals[8] = {inj_acc[i][0], inj_acc[i][1], inj_acc[i][2], inj_acc[i][3],
                                   inj_acc[i][4], inj_acc[i][5], inj_acc[i][6], inj_acc[i][7]};
            const int rbase = wr * 32 + 16 * i + 8 * h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                if (rloc < cnt) {
                    const float v = rounded(rounded(vals[e], a.kind) * inv_s, a.kind);
                    store(a.inject, a.kind, static_cast<long long>(m0 + rloc) * a.streams + c,
                          2.f * rounded(fast_sigmoid(v), a.kind));
                }
            }
        }
    }
}

// Fused HC up+mix+rot: 2-WG/CU (30.7 KiB LDS) 64x128x32 double-buffered WMMA + spread h_s prefetch + compact epilogue.
template <bool F16W, bool Fp8Out = false, typename ArgsT = Exl3HcUpMixRotArgs>
__device__ __forceinline__ void hc_up_mix_rot_body(const ArgsT& a) {
    constexpr int kHPasses = kHcUpBM / 16;  // 4

    int bx, by;
    hc_band_tile(bx, by);
    const int d0 = bx * kHcUpBN;
    const int m0 = a.m0 + by * kHcUpBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kHcUpBM, rows_end - m0);
    if (cnt <= 0 || d0 >= a.hidden) return;

    union StageMem {
        struct {
            uint16_t xs[2][kHcUpBM * kHcUpLd];
            uint16_t ws[2][kHcUpBN * kHcUpLd];
        } k;
        uint16_t h_tile[kHcUpBM * kHcHLd];
        float epi[kHcEpiRows][kHcLde];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const int h = lane >> 4, c = lane & 15;
    const bool do_norm = (a.rinv != nullptr);
    const int W = a.streams * a.hidden;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : W);
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden));
    const int steps = a.low / kHcUpBK;

    const int r0 = tid >> 2, c8 = tid & 3;
    const int hr0 = tid >> 4, hc = tid & 15;
    const f32x4 one4 = f32x4{1.f, 1.f, 1.f, 1.f};

    const int x_rloc = min(r0, cnt - 1);
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(
                            static_cast<const uint16_t*>(a.act) + static_cast<long long>(m0 + x_rloc) * a.low) +
                        c8;

    f32x8 mix[2][kHcUpTN] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};

    for (int s = 0; s < a.streams; ++s) {
        const long long w_s = static_cast<long long>(s * a.hidden + d0);
        const u32x4* wsrc0 = reinterpret_cast<const u32x4*>(a.w_up + (w_s + r0) * a.low) + c8;
        const u32x4* wsrc1 = reinterpret_cast<const u32x4*>(a.w_up + (w_s + r0 + 64) * a.low) + c8;

        u32x4 rx, rw0, rw1;
        auto fetch = [&](int step) {
            const int voff = step * 4;
            rx = *gl(xsrc + voff);
            rw0 = *gl(wsrc0 + voff);
            rw1 = *gl(wsrc1 + voff);
        };
        auto stash = [&](int buf) {
            if constexpr (F16W) {
                // hc_down_gates_f16 stores bf16-rounded act in fp16 bits, eliminating per-K-step conversion.
                *reinterpret_cast<u32x4*>(sm.k.xs[buf] + r0 * kHcUpLd + c8 * 8) = rx;
            } else {
                *reinterpret_cast<u32x4*>(sm.k.xs[buf] + r0 * kHcUpLd + c8 * 8) =
                    cvt_raw8_to_w<false>(rx, a.kind, 1.f, one4, one4, false);
            }
            *reinterpret_cast<u32x4*>(sm.k.ws[buf] + r0 * kHcUpLd + c8 * 8) = rw0;
            *reinterpret_cast<u32x4*>(sm.k.ws[buf] + (r0 + 64) * kHcUpLd + c8 * 8) = rw1;
        };

        f32x8 g[2][kHcUpTN] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};

        const int col_h = s * a.hidden + d0 + hc * 8;
        const uint16_t* h_st = uniform_ptr(static_cast<const uint16_t*>(a.h) + static_cast<long long>(s) * h_ss + d0) + hc * 8;
        u32x4 rh[kHPasses];
        float rrv[kHPasses];
        f32x4 hsc0 = one4, hsc1 = one4;
        auto prefetch_h = [&](int p) {
            const int rloc = min(hr0 + 16 * p, cnt - 1);
            const long long grow = m0 + rloc;
            rh[p] = *gl(reinterpret_cast<const u32x4*>(h_st + grow * h_rs));
            rrv[p] = do_norm ? a.rinv[grow * a.streams + s] : 1.f;
        };

        if (s > 0) hc_lds_sync();
        fetch(0);
        if (do_norm) {
            hsc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_h));
            hsc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_h + 4));
        }
        stash(0);
        hc_lds_sync();
        for (int step = 0; step < steps; ++step) {
            const int buf = step & 1;
            if (step + 1 < steps) fetch(step + 1);
            // Spread the 4 h_s row-pass loads across steps 1..4 (or 0..3 when steps==4) to smooth DRAM requests.
            const int p0 = (steps > kHPasses) ? 1 : 0;
            const int p = step - p0;
            if (p >= 0 && p < kHPasses) prefetch_h(p);
            if (step + 1 == steps && steps < kHPasses) {
                for (int q = steps; q < kHPasses; ++q) prefetch_h(q);
            }
            mma_pad32_up_step<F16W>(sm.k.xs[buf], sm.k.ws[buf], wr, wc, lane, g);
            if (step + 1 < steps) stash(buf ^ 1);
            hc_lds_sync();
        }

#pragma unroll
        for (int p = 0; p < kHPasses; ++p) {
            const int rloc = hr0 + 16 * p;
            if (rloc < cnt) {
                *reinterpret_cast<u32x4*>(sm.h_tile + rloc * kHcHLd + hc * 8) =
                    cvt_raw8_norm_kind(rh[p], a.kind, rrv[p], hsc0, hsc1, do_norm);
            }
        }
        hc_lds_sync();

        // Compile-time indexing keeps g/mix in VGPRs (0 spill); unrolled e=0..7 pipelines LDS + v_exp_f32.
        auto mix_frag = [&](int row_off, int col_off, f32x8 gv, f32x8& macc) {
            const int col = col_off + c;
            float out_v[8] = {macc[0], macc[1], macc[2], macc[3], macc[4], macc[5], macc[6], macc[7]};
            const float g_v[8] = {gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], gv[6], gv[7]};
            if (a.kind == 2) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = row_off + 8 * h + e;
                    if (rloc < cnt) {
                        const float xv = unpack_bf16(sm.h_tile[rloc * kHcHLd + col]);
                        const float gate = bf16_round_fast(fast_sigmoid(bf16_round_fast(g_v[e])));
                        out_v[e] += bf16_round_fast(gate * xv);
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = row_off + 8 * h + e;
                    if (rloc < cnt) {
                        const float xv = unpack_f16(sm.h_tile[rloc * kHcHLd + col]);
                        const float gate = rounded(fast_sigmoid(rounded(g_v[e], 1)), 1);
                        out_v[e] += rounded(gate * xv, 1);
                    }
                }
            }
            macc = f32x8{out_v[0], out_v[1], out_v[2], out_v[3], out_v[4], out_v[5], out_v[6], out_v[7]};
        };
        mix_frag(wr * 32, wc * 32, g[0][0], mix[0][0]);
        mix_frag(wr * 32, wc * 32 + 16, g[0][1], mix[0][1]);
        mix_frag(wr * 32 + 16, wc * 32, g[1][0], mix[1][0]);
        mix_frag(wr * 32 + 16, wc * 32 + 16, g[1][1], mix[1][1]);
    }

    const float inv_s = 1.f / static_cast<float>(a.streams);
    if (a.rot_count <= 0 && a.mixed_out == nullptr) return;

    const int col_base = d0 + 4 * lane;
    float suh_v[kHcMaxGroup][4];
    if (a.rot_count > 0) {
#pragma unroll
        for (int m = 0; m < kHcMaxGroup; ++m) {
            if (m < a.rot_count) load4_f16(a.suh[m], col_base, suh_v[m]);
        }
    }

    // Compact 4-pass coalesced epilogue (256B/wave store4_out for both rot_count==0 mhc and rot_count>0 ahc).
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 4; ++pass) {
        const int tw = pass >> 1;
        const int ti = pass & 1;
        const int rp = pass * 16;
        if (rp >= cnt) break;
        const int rn = min(kHcEpiRows, cnt - rp);
        hc_lds_sync();
        if (wr == tw) {
            const int c0 = wc * 32 + c, c1 = wc * 32 + 16 + c;
            const f32x8 m_lo = (ti == 0) ? mix[0][0] : mix[1][0];
            const f32x8 m_hi = (ti == 0) ? mix[0][1] : mix[1][1];
            const float lo_v[8] = {m_lo[0], m_lo[1], m_lo[2], m_lo[3], m_lo[4], m_lo[5], m_lo[6], m_lo[7]};
            const float hi_v[8] = {m_hi[0], m_hi[1], m_hi[2], m_hi[3], m_hi[4], m_hi[5], m_hi[6], m_hi[7]};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sm.epi[8 * h + e][c0] = (a.kind == 2) ? bf16_round_fast(lo_v[e] * inv_s) : rounded(lo_v[e] * inv_s, 1);
                sm.epi[8 * h + e][c1] = (a.kind == 2) ? bf16_round_fast(hi_v[e] * inv_s) : rounded(hi_v[e] * inv_s, 1);
            }
        }
        hc_lds_sync();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            if (rloc < rn) {
                const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][4 * lane]);
                const float xv[4] = {u4[0], u4[1], u4[2], u4[3]};
                const long long row_at = static_cast<long long>(m0 + rp + rloc) * a.hidden + col_base;
                if (a.mixed_out != nullptr) store4_out(a.mixed_out, a.kind, row_at, xv);
                if (a.rot_count > 0) {
#pragma unroll
                    for (int m = 0; m < kHcMaxGroup; ++m) {
                        if (m >= a.rot_count) break;
                        float v[4] = {xv[0] * suh_v[m][0], xv[1] * suh_v[m][1],
                                      xv[2] * suh_v[m][2], xv[3] * suh_v[m][3]};
                        fwht128(v, lane);
                        float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
                        if constexpr (Fp8Out) {
                            const long long sc_at = static_cast<long long>(d0 >> 7) * a.M + (m0 + rp + rloc);
                            store4_fp8_blk128(a.xh_fp8[m], a.xa_blk[m], row_at, sc_at, o4, lane);
                        } else {
                            store4_f16(a.xh[m], row_at, o4);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

#if TF_DEVICE_WMMA_GFX12
#define TF_HC_2WG_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_HC_2WG_LB __launch_bounds__(256)
#endif

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_down_gates_bf16(const Exl3HcDownArgs a) {
    hc_down_gates_body<false, true>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_down_gates_f16(const Exl3HcDownArgs a) {
    hc_down_gates_body<true, true>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_down_gates_n128_bf16(const Exl3HcDownArgs a) {
    hc_down_gates_body<false, false>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_down_gates_n128_f16(const Exl3HcDownArgs a) {
    hc_down_gates_body<true, false>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_up_mix_rot_bf16(const Exl3HcUpMixRotArgs a) {
    hc_up_mix_rot_body<false>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_up_mix_rot_f16(const Exl3HcUpMixRotArgs a) {
    hc_up_mix_rot_body<true>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_down_gates_w12_f16(const Exl3HcDownArgs a) {
#if TF_DEVICE_WMMA_GFX12
    hc_down_gates_w12_body<true>(a);
#else
    hc_down_gates_body<true, false>(a);
#endif
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_down_gates_w12_bf16(const Exl3HcDownArgs a) {
#if TF_DEVICE_WMMA_GFX12
    hc_down_gates_w12_body<false>(a);
#else
    hc_down_gates_body<false, false>(a);
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_down_gates_w12f_f16(const Exl3HcDownArgs a) {
    hc_down_gates_frag<true>(a);
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_down_gates_w12f_bf16(const Exl3HcDownArgs a) {
    hc_down_gates_frag<false>(a);
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_up_mix_rot_w12_f16(const Exl3HcUpMixRotArgs a) {
#if TF_DEVICE_WMMA_GFX12
    hc_up_mix_rot_w12_body<true>(a);
#else
    hc_up_mix_rot_body<true>(a);
#endif
}

extern "C" __global__ void TF_HC_2WG_LB
tf_exl3_hc_up_mix_rot_w12_bf16(const Exl3HcUpMixRotArgs a) {
#if TF_DEVICE_WMMA_GFX12
    hc_up_mix_rot_w12_body<false>(a);
#else
    hc_up_mix_rot_body<false>(a);
#endif
}

#if TF_DEVICE_WMMA_GFX12
#define TF_HC_UP_FP8(NAME_, FN_, F16_)                                                                         \
    extern "C" __global__ void TF_HC_2WG_LB NAME_(const Exl3HcUpMixRotFp8Args a) { FN_<F16_, true>(a); }
#else
#define TF_HC_UP_FP8(NAME_, FN_, F16_)                                                                         \
    extern "C" __global__ void TF_HC_2WG_LB NAME_(const Exl3HcUpMixRotFp8Args) {}
#endif
TF_HC_UP_FP8(tf_exl3_hc_up_mix_rot_fp8_f16, hc_up_mix_rot_body, true)
TF_HC_UP_FP8(tf_exl3_hc_up_mix_rot_fp8_bf16, hc_up_mix_rot_body, false)
TF_HC_UP_FP8(tf_exl3_hc_up_mix_rot_w12_fp8_f16, hc_up_mix_rot_w12_body, true)
TF_HC_UP_FP8(tf_exl3_hc_up_mix_rot_w12_fp8_bf16, hc_up_mix_rot_w12_body, false)
#undef TF_HC_UP_FP8
#undef TF_HC_2WG_LB

// 64x64x32 FP16-weight WMMA GEMM (20 KiB LDS, 128 threads = 2x2 waves) for unquantized F16 linears (and paired a+b).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_wmma(const Exl3PlainWmmaArgs a) {
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    int bx, by;
    hc_band_tile(bx, by);
    const int n_total = a.n1 + (a.w2 != nullptr ? a.n2 : 0);
    const int n0 = bx * BN;
    const int m0 = a.m0 + by * BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(BM, rows_end - m0);
    if (cnt <= 0 || n0 >= n_total) return;

    __shared__ __attribute__((aligned(16))) uint16_t xs[2][BM * LD];
    __shared__ __attribute__((aligned(16))) uint16_t ws[2][BN * LD];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 1;
    const int wc = wave & 1;
    const int r0 = tid >> 2, c8 = tid & 3;
    const int steps = a.K / BK;
    const f32x4 one4 = f32x4{1.f, 1.f, 1.f, 1.f};

    const u32x4* xsrc0 = reinterpret_cast<const u32x4*>(
                             static_cast<const uint16_t*>(a.x) + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) +
                         c8;
    const u32x4* xsrc1 = reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.x) +
                                                        static_cast<long long>(m0 + min(r0 + 32, cnt - 1)) * a.K) +
                         c8;
    auto w_ptr = [&](int col) -> const u32x4* {
        const int cl = min(col, n_total - 1);
        const uint16_t* base = (a.w2 != nullptr && cl >= a.n1) ? (a.w2 + static_cast<long long>(cl - a.n1) * a.K)
                                                               : (a.w1 + static_cast<long long>(cl) * a.K);
        return reinterpret_cast<const u32x4*>(base) + c8;
    };
    const u32x4* wsrc0 = w_ptr(n0 + r0);
    const u32x4* wsrc1 = w_ptr(n0 + r0 + 32);

    u32x4 rx0, rx1, rw0, rw1;
    auto fetch = [&](int step) {
        const int voff = step * 4;
        rx0 = *gl(xsrc0 + voff);
        rx1 = *gl(xsrc1 + voff);
        rw0 = *gl(wsrc0 + voff);
        rw1 = *gl(wsrc1 + voff);
    };
    auto stash = [&](int buf) {
        *reinterpret_cast<u32x4*>(xs[buf] + r0 * LD + c8 * 8) = cvt_raw8_to_w<true>(rx0, a.x_kind, 1.f, one4, one4, false);
        *reinterpret_cast<u32x4*>(xs[buf] + (r0 + 32) * LD + c8 * 8) =
            cvt_raw8_to_w<true>(rx1, a.x_kind, 1.f, one4, one4, false);
        *reinterpret_cast<u32x4*>(ws[buf] + r0 * LD + c8 * 8) = rw0;
        *reinterpret_cast<u32x4*>(ws[buf] + (r0 + 32) * LD + c8 * 8) = rw1;
    };

    f32x8 acc[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
    fetch(0);
    stash(0);
    hc_lds_sync();
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        if (step + 1 < steps) fetch(step + 1);
        mma_pad32_up_step<true>(xs[buf], ws[buf], wr, wc, lane, acc);
        if (step + 1 < steps) stash(buf ^ 1);
        hc_lds_sync();
    }

    const int h = lane >> 4, c = lane & 15;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = n0 + wc * 32 + 16 * j + c;
        if (col >= n_total) continue;
        const bool is2 = (a.w2 != nullptr && col >= a.n1);
        void* dst = is2 ? a.y2 : a.y1;
        const int stride = is2 ? a.n2 : a.n1;
        const int dcol = is2 ? (col - a.n1) : col;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float vals[8] = {acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                   acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]};
            const int rbase = wr * 32 + 16 * i + 8 * h;
#pragma clang loop unroll(disable)
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                if (rloc < cnt) store(dst, a.y_kind, static_cast<long long>(m0 + rloc) * stride + dcol, vals[e]);
            }
        }
    }
}
