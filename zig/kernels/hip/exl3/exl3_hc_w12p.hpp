#pragma once

// Prefill gfx12 2-WG/CU HC up+mix+rot (F16 W, BF16 act, 4 streams): pair-tree (t0+t1)+(t2+t3) with XOR phase s_i^(by&3), upfront tr_b128 h loads, 188 VGPRs, 26624 B LDS.

#include "exl3/exl3_hc_w12.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

template <bool Fp8Out = false, typename ArgsT = Exl3HcUpMixRotArgs>
__device__ __forceinline__ void hc_up_mix_rot_w12p_body(const ArgsT& a) {
    constexpr int BM = 64, BN = 128;
    int bx, by;
    if (a.h_row_stride > 0) {
        bx = static_cast<int>(blockIdx.x);
        by = static_cast<int>(blockIdx.y);
    } else {
        hc_band_tile(bx, by);
    }
    const int d0 = bx * BN;
    const int m0 = a.m0 + by * BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(BM, rows_end - m0);
    if (cnt <= 0 || d0 >= a.hidden) return;

    union UpW12pMem {
        struct {
            uint16_t xs[BM * kHcW12BK];
            uint16_t ws[BN * kHcW12BK];
        } k;
        uint16_t epi16[BM][kHcW12HLd];
    };
    __shared__ __attribute__((aligned(16))) UpW12pMem sm;
    __shared__ __attribute__((aligned(16))) float s_rinv[BM * kHcDownMaxInj];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const int h = lane >> 4, c = lane & 15;
    const int cg = (lane >> 3) & 1, vj = lane & 7;
    const bool do_norm = (a.rinv != nullptr);
    const int W = 4 * a.hidden;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : W);
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden));
    const int steps = a.low / kHcW12BK;
    const int r0 = tid >> 3, c8 = tid & 7;
    const uint16_t* act_base = static_cast<const uint16_t*>(a.act) + static_cast<long long>(m0) * a.low;
    const uint16_t* h_base = uniform_ptr(static_cast<const uint16_t*>(a.h));

    if (do_norm && tid < BM) {
        const long long grow = m0 + min(tid, cnt - 1);
        for (int s = 0; s < 4; ++s) s_rinv[s * BM + tid] = a.rinv[grow * 4 + s];
    }

    f32x8 pair0[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
    f32x8 pair1[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
    const int xmask = (a.h_row_stride > 0) ? 0 : (by & 3);

    for (int s_i = 0; s_i < 4; ++s_i) {
        const int s = s_i ^ xmask;
        const uint16_t* w_base = a.w_up + static_cast<long long>(s * a.hidden + d0) * a.low;
        u32x4 rx[2], rw[4];
        auto fetch = [&](int step) {
            const int koff = step * kHcW12BK + c8 * 8;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int rloc = min(r0 + 32 * q, cnt - 1);
                rx[q] = *gl(reinterpret_cast<const u32x4*>(act_base + static_cast<long long>(rloc) * a.low + koff));
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                rw[q] = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(r0 + 32 * q) * a.low + koff));
            }
        };
        auto stash = [&]() {
#pragma unroll
            for (int q = 0; q < 2; ++q) *reinterpret_cast<u32x4*>(sm.k.xs + hc_w12_off(r0 + 32 * q, c8)) = rx[q];
#pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<u32x4*>(sm.k.ws + hc_w12_off(r0 + 32 * q, c8)) = rw[q];
        };

        f32x8 g[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
        fetch(0);
        if (s_i > 0) hc_lds_sync();
        stash();
        hc_lds_sync();
        for (int step = 0; step < steps; ++step) {
            if (step + 1 < steps) fetch(step + 1);
            mma_w12_up64_step<true>(sm.k.xs, sm.k.ws, wr, wc, lane, g);
            if (step + 1 < steps) {
                hc_lds_sync();
                stash();
                hc_lds_sync();
            }
        }

        // Issue all 4 transposed h loads upfront for maximum memory-level parallelism.
        const uint16_t* h_s = uniform_ptr(h_base + static_cast<long long>(s) * h_ss + d0 + wc * 32);
        u32x4 ph[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rloc_tr = min(wr * 32 + 16 * i + 8 * h + vj, cnt - 1);
            const uint16_t* hr = h_s + static_cast<long long>(m0 + rloc_tr) * h_rs + 8 * cg;
            ph[i][0] = hc_load_tr_b128(hr);
            ph[i][1] = hc_load_tr_b128(hr + 16);
        }
        const float sc_j[2] = {
            do_norm ? a.scale[s * a.hidden + d0 + wc * 32 + c] : 1.f,
            do_norm ? a.scale[s * a.hidden + d0 + wc * 32 + 16 + c] : 1.f,
        };
        auto mix_exact = [&](int row_off, u32x4 h_tr, float sc_col, f32x8 gv, f32x8& macc) {
            float out_v[8] = {macc[0], macc[1], macc[2], macc[3], macc[4], macc[5], macc[6], macc[7]};
            const float g_v[8] = {gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], gv[6], gv[7]};
            float rv[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
            if (do_norm) {
                const f32x4 r0v = *reinterpret_cast<const f32x4*>(&s_rinv[s * BM + row_off + 8 * h]);
                const f32x4 r1v = *reinterpret_cast<const f32x4*>(&s_rinv[s * BM + row_off + 8 * h + 4]);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    rv[e] = r0v[e];
                    rv[e + 4] = r1v[e];
                }
            }
            uint16_t h16[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                h16[2 * q] = static_cast<uint16_t>(h_tr[q] & 0xFFFFu);
                h16[2 * q + 1] = static_cast<uint16_t>(h_tr[q] >> 16);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gx = bf16_round_fast(g_v[e]);
                const float sg = bf16_round_fast(__builtin_amdgcn_rcpf(1.f + __expf(-gx)));
                float xv = unpack_bf16(h16[e]);
                if (do_norm) xv = bf16_round_fast((xv * rv[e]) * sc_col);
                out_v[e] += bf16_round_fast(sg * xv);
            }
            macc = f32x8{out_v[0], out_v[1], out_v[2], out_v[3], out_v[4], out_v[5], out_v[6], out_v[7]};
        };
        f32x8 (&dst)[2][2] = (s_i < 2) ? pair0 : pair1;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mix_exact(wr * 32 + 16 * i, ph[i][0], sc_j[0], g[i][0], dst[i][0]);
            mix_exact(wr * 32 + 16 * i, ph[i][1], sc_j[1], g[i][1], dst[i][1]);
        }
    }

    // Commutative sum: (t0+t1)+(t2+t3) is bit-identical across all 4 XOR phases of s_i ^ (by & 3).
    f32x8 mix[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) mix[i][j] = pair0[i][j] + pair1[i][j];
    }

    if (a.rot_count <= 0) {
        if (a.mixed_out == nullptr) return;
        const float inv_s = 0.25f;
        uint16_t* mixed_out = static_cast<uint16_t*>(a.mixed_out);
        auto store_bf16 = [&](int rbase, int col0, f32x8 frag) __attribute__((always_inline)) {
            const float v[8] = {frag[0], frag[1], frag[2], frag[3], frag[4], frag[5], frag[6], frag[7]};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                const uint32_t b_me = static_cast<uint32_t>(bf16_rne(v[e] * inv_s));
                const uint32_t b_hi = __shfl_xor(b_me, 1, 32);
                if ((c & 1) == 0 && rloc < cnt) {
                    *reinterpret_cast<uint32_t*>(mixed_out + static_cast<long long>(m0 + rloc) * a.hidden + col0 + c) =
                        b_me | (b_hi << 16);
                }
            }
        };
        store_bf16(wr * 32 + 8 * h, d0 + wc * 32, mix[0][0]);
        store_bf16(wr * 32 + 8 * h, d0 + wc * 32 + 16, mix[0][1]);
        store_bf16(wr * 32 + 16 + 8 * h, d0 + wc * 32, mix[1][0]);
        store_bf16(wr * 32 + 16 + 8 * h, d0 + wc * 32 + 16, mix[1][1]);
        return;
    }
    hc_up_epi16_1pass<Fp8Out>(sm.epi16, a, mix, m0, d0, cnt, wave, wr, wc, lane);
}

// Prefill gfx12 1x-h-read BN=256 BK=64 direct-W HC down+gates (16 KiB dbl-buf xs, 189 VGPRs, 0 spills).
__device__ __forceinline__ void hc_down_gates_w12p_body(const Exl3HcDownArgs& a) {
    constexpr int BM = 64, BN = 256, TN = 4;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * BN;
    const int m0 = a.m0 + by * BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(BM, rows_end - m0);
    if (cnt <= 0 || n0 >= a.low) return;

    __shared__ __attribute__((aligned(16))) uint16_t xs[2][BM * kHcW12BK];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const bool do_norm = (a.part_sq != nullptr);
    const bool do_inj = (a.inject != nullptr) && (bx == static_cast<int>(gridDim.x) - 1);
    const bool has_inj = do_inj && (wc < 2);
    const int W = a.streams * a.hidden;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : W);
    const int h_ss = uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden);
    const int steps_per_s = a.hidden / kHcW12BK;
    const int r0 = tid >> 3, c8 = tid & 7;
    const int rloc0 = min(r0, cnt - 1), rloc1 = min(r0 + 32, cnt - 1);
    const uint16_t* h_base = uniform_ptr(static_cast<const uint16_t*>(a.h));

    const int arow = wr * 32 + (lane & 15);
    const int bcol = n0 + wc * (16 * TN) + (lane & 15);
    const int kc_half = lane >> 4;
    const uint16_t* w_row[TN] = {
        a.w + static_cast<long long>(min(bcol + 0, a.low - 1)) * W + kc_half * 8,
        a.w + static_cast<long long>(min(bcol + 16, a.low - 1)) * W + kc_half * 8,
        a.w + static_cast<long long>(min(bcol + 32, a.low - 1)) * W + kc_half * 8,
        a.w + static_cast<long long>(min(bcol + 48, a.low - 1)) * W + kc_half * 8,
    };
    const uint16_t* wi_row = a.w + static_cast<long long>(a.low + min(lane & 15, a.streams - 1)) * W + kc_half * 8;

    f32x8 acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};
    f32x8 inj_acc = f32x8{};

    int buf = 0;
    for (int st = 0; st < a.streams; ++st) {
        float rv[2] = {1.f, 1.f};
        if (do_norm) {
            if (r0 < cnt) {
                const long long gr = m0 + r0;
                rv[0] = compute_rinv(a.part_sq, gr, st, a.streams, a.nb_h, a.hidden, a.eps);
                if (bx == 0 && c8 == 0 && a.rinv_out != nullptr) a.rinv_out[gr * a.streams + st] = rv[0];
            }
            if (r0 + 32 < cnt) {
                const long long gr = m0 + r0 + 32;
                rv[1] = compute_rinv(a.part_sq, gr, st, a.streams, a.nb_h, a.hidden, a.eps);
                if (bx == 0 && c8 == 0 && a.rinv_out != nullptr) a.rinv_out[gr * a.streams + st] = rv[1];
            }
        }
        const int col_st = st * a.hidden;
        const uint16_t* h_st = uniform_ptr(h_base + static_cast<long long>(st) * h_ss);
        const uint16_t* xsrc0 = h_st + static_cast<long long>(m0 + rloc0) * h_rs + c8 * 8;
        const uint16_t* xsrc1 = h_st + static_cast<long long>(m0 + rloc1) * h_rs + c8 * 8;
        u32x4 rx[2];
        f32x4 sc0 = f32x4{1.f, 1.f, 1.f, 1.f}, sc1 = f32x4{1.f, 1.f, 1.f, 1.f};

        auto fetch_x = [&](int step) {
            const int koff = step * kHcW12BK;
            rx[0] = *gl(reinterpret_cast<const u32x4*>(xsrc0 + koff));
            rx[1] = *gl(reinterpret_cast<const u32x4*>(xsrc1 + koff));
            if (do_norm) {
                const int col = col_st + koff + c8 * 8;
                sc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col));
                sc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col + 4));
            }
        };
        auto stash_x = [&](int b) {
            *reinterpret_cast<u32x4*>(xs[b] + hc_w12_off(r0, c8)) =
                cvt_raw8_to_w<true>(rx[0], a.kind, rv[0], sc0, sc1, do_norm);
            *reinterpret_cast<u32x4*>(xs[b] + hc_w12_off(r0 + 32, c8)) =
                cvt_raw8_to_w<true>(rx[1], a.kind, rv[1], sc0, sc1, do_norm);
        };

        fetch_x(0);
        stash_x(buf);
        hc_lds_sync();

        for (int step = 0; step < steps_per_s; ++step) {
            const int cur_b = buf;
            const int nxt_b = buf ^ 1;
            if (step + 1 < steps_per_s) fetch_x(step + 1);

            const int wk_base = col_st + step * kHcW12BK;
            u32x4 bw_cur[TN], bwi_cur = u32x4{0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < TN; ++j) bw_cur[j] = *gl(reinterpret_cast<const u32x4*>(w_row[j] + wk_base));
            if (has_inj) bwi_cur = *gl(reinterpret_cast<const u32x4*>(wi_row + wk_base));

#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                u32x4 bw_nxt[TN], bwi_nxt = u32x4{0, 0, 0, 0};
                if (kk + 1 < 4) {
                    const int wk_n = wk_base + (kk + 1) * 16;
#pragma unroll
                    for (int j = 0; j < TN; ++j) bw_nxt[j] = *gl(reinterpret_cast<const u32x4*>(w_row[j] + wk_n));
                    if (has_inj) bwi_nxt = *gl(reinterpret_cast<const u32x4*>(wi_row + wk_n));
                }
                const int kc = kk * 2 + kc_half;
                const f16x8 a0 = *reinterpret_cast<const f16x8*>(xs[cur_b] + hc_w12_off(arow, kc));
                const f16x8 a1 = *reinterpret_cast<const f16x8*>(xs[cur_b] + hc_w12_off(arow + 16, kc));
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const f16x8 bj = *reinterpret_cast<const f16x8*>(&bw_cur[j]);
                    acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bj, acc[0][j]);
                    acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bj, acc[1][j]);
                }
                if (has_inj) {
                    const f16x8 bi = *reinterpret_cast<const f16x8*>(&bwi_cur);
                    inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((wc == 0) ? a0 : a1, bi, inj_acc);
                }
                if (kk + 1 < 4) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) bw_cur[j] = bw_nxt[j];
                    bwi_cur = bwi_nxt;
                }
            }

            if (step + 1 < steps_per_s) {
                stash_x(nxt_b);
                hc_lds_sync();
                buf = nxt_b;
            }
        }
        buf ^= 1;
    }

    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int col = n0 + wc * (16 * TN) + 16 * j + c;
#pragma unroll
        for (int i = 0; i < 2; ++i) hc_down_emit_low<true>(a, m0, cnt, wr * 32 + 16 * i + 8 * h, col, inv_s, acc[i][j]);
    }
    if (has_inj && c < a.streams) hc_down_emit_inject(a, m0, cnt, wr * 32 + 16 * wc + 8 * h, c, inv_s, inj_acc);
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256)
#if TF_DEVICE_WMMA_GFX12
    __attribute__((amdgpu_waves_per_eu(8)))
#endif
tf_exl3_hc_down_gates_w12p_f16(const Exl3HcDownArgs a) {
#if TF_DEVICE_WMMA_GFX12
    hc_down_gates_w12p_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_exl3_hc_up_mix_rot_w12p_f16(const Exl3HcUpMixRotArgs a) {
#if TF_DEVICE_WMMA_GFX12
    hc_up_mix_rot_w12p_body<false>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_exl3_hc_up_mix_rot_w12p_fp8_f16(const Exl3HcUpMixRotFp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    hc_up_mix_rot_w12p_body<true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace
