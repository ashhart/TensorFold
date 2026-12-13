#pragma once

// High-throughput gfx12 BK=64 XOR-swizzled 2-WG/CU HC down (64x128x64) & up+mix+rot (post-K load_tr_b128).

#include "exl3/exl3_hc_helpers.hpp"

namespace {

constexpr int kHcW12BK = 64;
constexpr int kHcW12BN = 128;
constexpr int kHcW12HLd = kHcW12BN + 8;  // 136 halves (16B-aligned, bank-conflict-free)

__device__ __forceinline__ int hc_w12_off(int r, int c) { return r * kHcW12BK + 8 * (c ^ (r & 7)); }

// XOR-swizzled 64-deep 2xTN WMMA step (4x16-deep -> 16 or 32 WMMAs/step) + balanced 4-wave inject (wc < 2).
template <bool F16W, int TN>
__device__ __forceinline__ void mma_w12_down_step(const uint16_t* xs, const uint16_t* ws, const u32x4 bi_cur[4],
                                                  int wr, int wc, int lane, bool has_inj,
                                                  f32x8 acc[2][TN], f32x8& inj_acc) {
#if TF_DEVICE_WMMA_GFX12
    const int arow = wr * 32 + (lane & 15);
    const int bcol = wc * (16 * TN) + (lane & 15);
    const int kc_half = lane >> 4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int kc = kk * 2 + kc_half;
        if constexpr (F16W) {
            const f16x8 a0 = *reinterpret_cast<const f16x8*>(xs + hc_w12_off(arow, kc));
            const f16x8 a1 = *reinterpret_cast<const f16x8*>(xs + hc_w12_off(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const f16x8 bj = *reinterpret_cast<const f16x8*>(ws + hc_w12_off(bcol + 16 * j, kc));
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bj, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bj, acc[1][j]);
            }
            if (has_inj) {
                const f16x8 bi = *reinterpret_cast<const f16x8*>(&bi_cur[kk]);
                inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((wc == 0) ? a0 : a1, bi, inj_acc);
            }
        } else {
            const bf16x8 a0 = *reinterpret_cast<const bf16x8*>(xs + hc_w12_off(arow, kc));
            const bf16x8 a1 = *reinterpret_cast<const bf16x8*>(xs + hc_w12_off(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const bf16x8 bj = *reinterpret_cast<const bf16x8*>(ws + hc_w12_off(bcol + 16 * j, kc));
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
            }
            if (has_inj) {
                const bf16x8 bi = *reinterpret_cast<const bf16x8*>(&bi_cur[kk]);
                inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12((wc == 0) ? a0 : a1, bi, inj_acc);
            }
        }
    }
#else
    (void)xs; (void)ws; (void)bi_cur; (void)wr; (void)wc; (void)lane; (void)has_inj; (void)acc; (void)inj_acc;
#endif
}

// XOR-swizzled 64-deep 2x2 WMMA step for 2-WG/CU 64x128x64 hc_up_mix_rot (only 4 K-steps/stream).
template <bool F16W>
__device__ __forceinline__ void mma_w12_up64_step(const uint16_t* xs, const uint16_t* ws, int wr, int wc, int lane,
                                                  f32x8 acc[2][2]) {
#if TF_DEVICE_WMMA_GFX12
    const int arow = wr * 32 + (lane & 15);
    const int bcol = wc * 32 + (lane & 15);
    const int kc_half = lane >> 4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int kc = kk * 2 + kc_half;
        if constexpr (F16W) {
            const f16x8 a0 = *reinterpret_cast<const f16x8*>(xs + hc_w12_off(arow, kc));
            const f16x8 a1 = *reinterpret_cast<const f16x8*>(xs + hc_w12_off(arow + 16, kc));
            const f16x8 b0 = *reinterpret_cast<const f16x8*>(ws + hc_w12_off(bcol, kc));
            const f16x8 b1 = *reinterpret_cast<const f16x8*>(ws + hc_w12_off(bcol + 16, kc));
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[1][1]);
        } else {
            const bf16x8 a0 = *reinterpret_cast<const bf16x8*>(xs + hc_w12_off(arow, kc));
            const bf16x8 a1 = *reinterpret_cast<const bf16x8*>(xs + hc_w12_off(arow + 16, kc));
            const bf16x8 b0 = *reinterpret_cast<const bf16x8*>(ws + hc_w12_off(bcol, kc));
            const bf16x8 b1 = *reinterpret_cast<const bf16x8*>(ws + hc_w12_off(bcol + 16, kc));
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc[1][1]);
        }
    }
#else
    (void)xs; (void)ws; (void)wr; (void)wc; (void)lane; (void)acc;
#endif
}

// hc_down epilogue: silu(mean over streams) of 8 low-rank rows at one column, rounded as the activation kind.
template <bool F16W>
__device__ __forceinline__ void hc_down_emit_low(const Exl3HcDownArgs& a, int m0, int cnt, int rbase, int col,
                                                 float inv_s, f32x8 frag) {
    if (col >= a.low) return;
    const float vals[8] = {frag[0], frag[1], frag[2], frag[3], frag[4], frag[5], frag[6], frag[7]};
    if (a.kind == 2) {
        float xv[8], sv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xv[e] = bf16_round_fast(bf16_round_fast(vals[e]) * inv_s);
        hc_silu8_bf16_exact(xv, sv);
        if constexpr (F16W) {
            __half* dst = static_cast<__half*>(a.act);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                if (rloc < cnt) dst[static_cast<long long>(m0 + rloc) * a.low + col] = __float2half_rn(bf16_round_fast(sv[e]));
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(a.act);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                if (rloc < cnt) dst[static_cast<long long>(m0 + rloc) * a.low + col] = static_cast<uint16_t>(bf16_rne(sv[e]));
            }
        }
    } else {
        float xv[8], sv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xv[e] = rounded(rounded(vals[e], 1) * inv_s, 1);
        hc_silu8_f16_exact(xv, sv);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rloc = rbase + e;
            if (rloc < cnt) store(a.act, 1, static_cast<long long>(m0 + rloc) * a.low + col, sv[e]);
        }
    }
}

// hc_down epilogue: 2 * sigmoid(mean over streams) of 8 rows at one inject stream column.
__device__ __forceinline__ void hc_down_emit_inject(const Exl3HcDownArgs& a, int m0, int cnt, int rbase, int c,
                                                    float inv_s, f32x8 inj_acc) {
    const float vals[8] = {inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3], inj_acc[4], inj_acc[5], inj_acc[6], inj_acc[7]};
    float xv[8], sg[8];
    if (a.kind == 2) {
#pragma unroll
        for (int e = 0; e < 8; ++e) xv[e] = bf16_round_fast(bf16_round_fast(vals[e]) * inv_s);
        hc_sigmoid8_bf16_exact(xv, sg);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rloc = rbase + e;
            if (rloc < cnt) store(a.inject, 2, static_cast<long long>(m0 + rloc) * a.streams + c, 2.f * bf16_round_fast(sg[e]));
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) xv[e] = rounded(rounded(vals[e], 1) * inv_s, 1);
        hc_sigmoid8_f16_exact(xv, sg);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rloc = rbase + e;
            if (rloc < cnt) store(a.inject, 1, static_cast<long long>(m0 + rloc) * a.streams + c, 2.f * rounded(sg[e], 1));
        }
    }
}

// BK=64 single-buffered XOR-swizzled hc_down_gates (64x128x64, 24 KiB LDS, 2 WGs/CU, balanced 4-wave inject).
template <bool F16W>
__device__ __forceinline__ void hc_down_gates_w12_body(const Exl3HcDownArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int TN = 2;

    // Raw (bx, by) order co-schedules bx=0 and bx=1 on the same row tile so h is shared in L2 across CUs.
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * BN;
    const int m0 = a.m0 + by * BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(BM, rows_end - m0);
    if (cnt <= 0 || n0 >= a.low) return;

    __shared__ __attribute__((aligned(16))) uint16_t xs[BM * kHcW12BK];
    __shared__ __attribute__((aligned(16))) uint16_t ws[BN * kHcW12BK];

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
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden));
    const int steps_per_s = a.hidden / kHcW12BK;
    const int r0 = tid >> 3, c8 = tid & 7;
    const uint16_t* xsrc[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int rloc = min(r0 + 32 * q, cnt - 1);
        xsrc[q] = static_cast<const uint16_t*>(a.h) + static_cast<long long>(m0 + rloc) * h_rs + c8 * 8;
    }
    const u32x4* wsrc[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int wr_i = min(n0 + r0 + 32 * q, a.low - 1);
        wsrc[q] = reinterpret_cast<const u32x4*>(a.w + static_cast<long long>(wr_i) * W) + c8;
    }
    const int inj_row = a.low + min(lane & 15, a.streams - 1);
    const u32x4* winj_src = reinterpret_cast<const u32x4*>(a.w + static_cast<long long>(inj_row) * W) + (lane >> 4);

    f32x8 acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};
    f32x8 inj_acc = f32x8{};

    for (int st = 0; st < a.streams; ++st) {
        float rv[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            rv[q] = 1.f;
            const int rloc = r0 + 32 * q;
            if (do_norm && rloc < cnt) {
                const long long grow = m0 + rloc;
                rv[q] = compute_rinv(a.part_sq, grow, st, a.streams, a.nb_h, a.hidden, a.eps);
                if (bx == 0 && c8 == 0 && a.rinv_out != nullptr) a.rinv_out[grow * a.streams + st] = rv[q];
            }
        }

        const int col_st = st * a.hidden;
        const int st_vec = st * steps_per_s * 8;
        const long long h_st_off = static_cast<long long>(st) * h_ss;
        u32x4 rx[2], rw[4], bi_next[4];
        f32x4 sc0 = f32x4{1.f, 1.f, 1.f, 1.f}, sc1 = f32x4{1.f, 1.f, 1.f, 1.f};

        auto fetch = [&](int step) {
            const int soff = step * 8;
            const int voff = st_vec + soff;
            const long long xoff = h_st_off + step * kHcW12BK;
#pragma unroll
            for (int q = 0; q < 2; ++q) rx[q] = *gl(reinterpret_cast<const u32x4*>(xsrc[q] + xoff));
#pragma unroll
            for (int q = 0; q < 4; ++q) rw[q] = *gl(wsrc[q] + voff);
            if (has_inj) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) bi_next[kk] = *gl(winj_src + voff + kk * 2);
            }
            if (do_norm) {
                const int col = col_st + step * kHcW12BK + c8 * 8;
                sc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col));
                sc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col + 4));
            }
        };
        auto stash = [&]() {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                *reinterpret_cast<u32x4*>(xs + hc_w12_off(r0 + 32 * q, c8)) =
                    cvt_raw8_to_w<F16W>(rx[q], a.kind, rv[q], sc0, sc1, do_norm);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<u32x4*>(ws + hc_w12_off(r0 + 32 * q, c8)) = rw[q];
        };

        fetch(0);
        if (st > 0) hc_lds_sync();
        stash();
        hc_lds_sync();
        for (int step = 0; step < steps_per_s; ++step) {
            u32x4 bi_cur[4];
            if (has_inj) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) bi_cur[kk] = bi_next[kk];
            }
            if (step + 1 < steps_per_s) fetch(step + 1);
            mma_w12_down_step<F16W, TN>(xs, ws, bi_cur, wr, wc, lane, has_inj, acc, inj_acc);
            if (step + 1 < steps_per_s) {
                hc_lds_sync();
                stash();
                hc_lds_sync();
            }
        }
    }

    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int col = n0 + wc * (16 * TN) + 16 * j + c;
#pragma unroll
        for (int i = 0; i < 2; ++i) hc_down_emit_low<F16W>(a, m0, cnt, wr * 32 + 16 * i + 8 * h, col, inv_s, acc[i][j]);
    }
    if (has_inj && c < a.streams) hc_down_emit_inject(a, m0, cnt, wr * 32 + 16 * wc + 8 * h, c, inv_s, inj_acc);
#else
    (void)a;
#endif
}

// 1-pass 64-row uint16_t epilogue (17.4 KiB <= 24 KiB LDS, 1 barrier instead of 8, direct uint2 mixed_out store).
template <bool Fp8Out, typename ArgsT>
__device__ __forceinline__ void hc_up_epi16_1pass(uint16_t epi16[64][kHcW12HLd], const ArgsT& a,
                                                  const f32x8 mix[2][2], int m0, int d0, int cnt,
                                                  int wave, int wr, int wc, int lane) {
    if (a.rot_count <= 0 && a.mixed_out == nullptr) return;
    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    const int col_base = d0 + 4 * lane;

    float suh_v[kHcMaxGroup][4];
    if (a.rot_count > 0) {
#pragma unroll
        for (int m = 0; m < kHcMaxGroup; ++m) {
            if (m < a.rot_count) load4_f16(a.suh[m], col_base, suh_v[m]);
        }
    }

    hc_lds_sync();
    const int c0 = wc * 32 + c, c1 = wc * 32 + 16 + c;
    const int rbase = wr * 32 + 8 * h;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float lo_v[8] = {mix[i][0][0], mix[i][0][1], mix[i][0][2], mix[i][0][3],
                               mix[i][0][4], mix[i][0][5], mix[i][0][6], mix[i][0][7]};
        const float hi_v[8] = {mix[i][1][0], mix[i][1][1], mix[i][1][2], mix[i][1][3],
                               mix[i][1][4], mix[i][1][5], mix[i][1][6], mix[i][1][7]};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = rbase + 16 * i + e;
            if (a.kind == 2) {
                epi16[r][c0] = static_cast<uint16_t>(bf16_rne(lo_v[e] * inv_s));
                epi16[r][c1] = static_cast<uint16_t>(bf16_rne(hi_v[e] * inv_s));
            } else {
                epi16[r][c0] = __half_as_ushort(__float2half_rn(lo_v[e] * inv_s));
                epi16[r][c1] = __half_as_ushort(__float2half_rn(hi_v[e] * inv_s));
            }
        }
    }
    hc_lds_sync();

#pragma clang loop unroll(disable)
    for (int p = 0; p < 8; ++p) {
        const int rloc = wave + 8 * p;
        if (rloc < cnt) {
            const uint2 raw2 = *reinterpret_cast<const uint2*>(&epi16[rloc][4 * lane]);
            const long long row_at = static_cast<long long>(m0 + rloc) * a.hidden + col_base;
            if (a.mixed_out != nullptr) {
                *reinterpret_cast<uint2*>(static_cast<uint16_t*>(a.mixed_out) + row_at) = raw2;
            }
            if (a.rot_count > 0) {
                float xv[4];
                if (a.kind == 2) {
                    xv[0] = __uint_as_float(raw2.x << 16);
                    xv[1] = __uint_as_float(raw2.x & 0xFFFF0000u);
                    xv[2] = __uint_as_float(raw2.y << 16);
                    xv[3] = __uint_as_float(raw2.y & 0xFFFF0000u);
                } else {
                    const __half2 h0 = *reinterpret_cast<const __half2*>(&raw2.x);
                    const __half2 h1 = *reinterpret_cast<const __half2*>(&raw2.y);
                    xv[0] = __low2float(h0);
                    xv[1] = __high2float(h0);
                    xv[2] = __low2float(h1);
                    xv[3] = __high2float(h1);
                }
#pragma unroll
                for (int m = 0; m < kHcMaxGroup; ++m) {
                    if (m >= a.rot_count) break;
                    float v[4] = {xv[0] * suh_v[m][0], xv[1] * suh_v[m][1],
                                  xv[2] * suh_v[m][2], xv[3] * suh_v[m][3]};
                    fwht128_fast(v, lane);
                    const float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
                    if constexpr (Fp8Out) {
                        const long long sc_at = static_cast<long long>(d0 >> 7) * a.M + (m0 + rloc);
                        store4_fp8_blk128(a.xh_fp8[m], a.xa_blk[m], row_at, sc_at, o4, lane);
                    } else {
                        store4_f16(a.xh[m], row_at, o4);
                    }
                }
            }
        }
    }
}

// 2-WG/CU 64x128x64 sgl-buf XOR-swizzled hc_up_mix_rot: post-K-loop global_load_tr_b128 h load, tie-guarded v_rcp_f32 sigmoid, and DPP/permlanex16 FWHT.
template <bool F16W, bool Fp8Out = false, typename ArgsT = Exl3HcUpMixRotArgs>
__device__ __forceinline__ void hc_up_mix_rot_w12_body(const ArgsT& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = 64;
    constexpr int BN = 128;

    int bx, by;
    hc_band_tile(bx, by);
    const int d0 = bx * BN;
    const int m0 = a.m0 + by * BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(BM, rows_end - m0);
    if (cnt <= 0 || d0 >= a.hidden) return;

    union UpW12Mem {
        struct {
            uint16_t xs[BM * kHcW12BK];
            uint16_t ws[BN * kHcW12BK];
        } k;
        uint16_t epi16[BM][kHcW12HLd];
    };
    __shared__ __attribute__((aligned(16))) UpW12Mem sm;
    __shared__ __attribute__((aligned(16))) float s_rinv[BM * kHcDownMaxInj];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const int h = lane >> 4, c = lane & 15;
    const int cg = (lane >> 3) & 1, vj = lane & 7;
    const bool do_norm = (a.rinv != nullptr);
    const int W = a.streams * a.hidden;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : W);
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden));
    const int steps = a.low / kHcW12BK;
    const int r0 = tid >> 3, c8 = tid & 7;
    const f32x4 one4 = f32x4{1.f, 1.f, 1.f, 1.f};
    const uint16_t* act_base = static_cast<const uint16_t*>(a.act) + static_cast<long long>(m0) * a.low;
    const uint16_t* h_base = uniform_ptr(static_cast<const uint16_t*>(a.h));

    if (do_norm && tid < BM) {
        const long long grow = m0 + min(tid, cnt - 1);
        for (int s = 0; s < a.streams; ++s) s_rinv[s * BM + tid] = a.rinv[grow * a.streams + s];
    }

    f32x8 mix[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};

    for (int s = 0; s < a.streams; ++s) {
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
            for (int q = 0; q < 2; ++q) {
                const u32x4 xv = F16W ? rx[q] : cvt_raw8_to_w<false>(rx[q], a.kind, 1.f, one4, one4, false);
                *reinterpret_cast<u32x4*>(sm.k.xs + hc_w12_off(r0 + 32 * q, c8)) = xv;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                *reinterpret_cast<u32x4*>(sm.k.ws + hc_w12_off(r0 + 32 * q, c8)) = rw[q];
            }
        };

        f32x8 g[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
        fetch(0);
        if (s > 0) hc_lds_sync();
        stash();
        hc_lds_sync();
        for (int step = 0; step < steps; ++step) {
            if (step + 1 < steps) fetch(step + 1);
            mma_w12_up64_step<F16W>(sm.k.xs, sm.k.ws, wr, wc, lane, g);
            if (step + 1 < steps) {
                hc_lds_sync();
                stash();
                hc_lds_sync();
            }
        }

        // Load h directly into WMMA fragment layout AFTER K-loop via load_tr_b128 (zero h_tile LDS, vgpr=170).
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

        auto mix_frag_tr = [&](int row_off, u32x4 h_tr, float sc_col, f32x8 gv, f32x8& macc) {
            float out_v[8] = {macc[0], macc[1], macc[2], macc[3], macc[4], macc[5], macc[6], macc[7]};
            const float g_v[8] = {gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], gv[6], gv[7]};
            float rv[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
            if (do_norm) {
                const f32x4 r0 = *reinterpret_cast<const f32x4*>(&s_rinv[s * BM + row_off + 8 * h]);
                const f32x4 r1 = *reinterpret_cast<const f32x4*>(&s_rinv[s * BM + row_off + 8 * h + 4]);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    rv[e] = r0[e];
                    rv[e + 4] = r1[e];
                }
            }
            uint16_t h16[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                h16[2 * q] = static_cast<uint16_t>(h_tr[q] & 0xFFFFu);
                h16[2 * q + 1] = static_cast<uint16_t>(h_tr[q] >> 16);
            }
            if (a.kind == 2) {
                float gx[8], sg[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) gx[e] = bf16_round_fast(g_v[e]);
                hc_sigmoid8_bf16_exact(gx, sg);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float xv = unpack_bf16(h16[e]);
                    if (do_norm) xv = bf16_round_fast((xv * rv[e]) * sc_col);
                    out_v[e] += bf16_round_fast(bf16_round_fast(sg[e]) * xv);
                }
            } else {
                float gx[8], sg[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) gx[e] = rounded(g_v[e], 1);
                hc_sigmoid8_f16_exact(gx, sg);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float xv = unpack_f16(h16[e]);
                    if (do_norm) xv = rounded((xv * rv[e]) * sc_col, 1);
                    out_v[e] += rounded(rounded(sg[e], 1) * xv, 1);
                }
            }
            macc = f32x8{out_v[0], out_v[1], out_v[2], out_v[3], out_v[4], out_v[5], out_v[6], out_v[7]};
        };
        mix_frag_tr(wr * 32, ph[0][0], sc_j[0], g[0][0], mix[0][0]);
        mix_frag_tr(wr * 32, ph[0][1], sc_j[1], g[0][1], mix[0][1]);
        mix_frag_tr(wr * 32 + 16, ph[1][0], sc_j[0], g[1][0], mix[1][0]);
        mix_frag_tr(wr * 32 + 16, ph[1][1], sc_j[1], g[1][1], mix[1][1]);
    }

    hc_up_epi16_1pass<Fp8Out>(sm.epi16, a, mix, m0, d0, cnt, wave, wr, wc, lane);
#else
    (void)a;
#endif
}

}  // namespace
