#pragma once

// Shared cooperative 256T gfx12 FP8 WMMA EXL3 dense tile (BM=256, BN=128, BK=32) with per-128-K block scales. Epilogue interface matches `dense_tile_f16_core`: `EmitFn(long long g_row, int col_base, const float (&o4)[4], int lane)` where each N-block `nb` is 128 contiguous columns (1 GDN head) for coordinated conv-in-qkv epilogue fusion.

#include "exl3/exl3_dense_body.hpp"

namespace tf {
namespace exl3 {

#if TF_DEVICE_WMMA_GFX12
// Cooperative 256T (WA=4, WW=2, TA=4, TW=4): BM=256, BN=128, BK=32, 0-conflict ds_load_b128, L2-cached weights. `xa_blk` has layout [K / 128, M] (row-contiguous per 128-K block for L1-cached vectorized rescaling every 4 K-steps).
template <int K2, typename EmitFn>
__device__ __forceinline__ void dense_tile_fp8_core(const uint8_t* xh_fp8, const float* xa_blk, const uint32_t* T,
                                                    long long stride_k, long long stride_nb, const __half* svh,
                                                    int block_row0, int rows_end, int nb, int M, int K, EmitFn&& emit) {
    constexpr int TW = 4 * K2;
    constexpr int kBK = 32;
    constexpr int kTileWVec4 = 2 * K2;  // 2 * TW / 4 <= 32 u32x4 chunks per N-tile (<= 1 load/lane)
    constexpr int kEpiRows = 32;

    const int cnt = min(kDenBM, rows_end - block_row0);
    if (cnt <= 0) return;

    union StageMem {
        struct {
            u32x2 sa[2][2][kDenBM][2];  // [buf][khalf][row][xc]: 16 KiB, 0-conflict ds_load_b128 on [row][0..1]
            u32x4 sw[2][8][32];         // [buf][ntile][lane]: 8 KiB, decoded FP8 B frags (b0 in xy, b1 in zw)
            uint32_t ws[8][2 * TW];     // [wave][ks*TW + w]: 1..4 KiB wave-private raw trellis staging
            float s_rat[kDenBM];        // 1 KiB cooperative per-row ratio staging (<= 29.7 KiB total -> 2 WGs/CU)
        } k;
        float epi[kEpiRows][kDenLDE];   // 16.9 KiB (8 passes of 32 rows)
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;  // 0..255
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wa = uniform_i32(wave >> 1);
    const int ww = uniform_i32(wave & 1);
    const int khalf = lane >> 4, l15 = lane & 15;

    const uint32_t* t_base = uniform_ptr(T + static_cast<long long>(nb) * stride_nb);
    const int col_base = nb * 128 + 4 * lane;

    const bool w_ok = lane < kTileWVec4;
    const int wl = w_ok ? lane : 0;
    const int ks_t = (wl >= K2) ? 1 : 0;
    const int woff_t = (wl - ks_t * K2) * 4;
    const uint32_t* w_base = t_base + wave * TW + static_cast<long long>(ks_t) * stride_k + woff_t;
    const int steps = K / kBK;
    const int nb_k = K >> 7;
    const CompactWin<K2> win(lane);

    const uint8_t* x_base = xh_fp8 + static_cast<long long>(block_row0) * K;
    const int xr0 = tid >> 1, xc = tid & 1;
    const int xr1 = xr0 + 128;
    const int r0_c = min(xr0, cnt - 1);
    const int r1_c = min(xr1, cnt - 1);
    const u32x4* xsrc0 = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(r0_c) * K) + xc;
    const u32x4* xsrc1 = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(r1_c) * K) + xc;
    const int arow0 = wa * 64 + l15;

    u32x4 rx0, rx1, rw;

    auto fetch = [&](int s) {
        rx0 = *gl(xsrc0 + s * 2);
        rx1 = *gl(xsrc1 + s * 2);
        if (w_ok) {
            const u32x4* wp = reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(s * 2) * stride_k);
            rw = *gl(wp);
        }
    };

    auto stash = [&](int buf) {
        sm.k.sa[buf][0][xr0][xc] = u32x2{rx0[0], rx0[1]};
        sm.k.sa[buf][1][xr0][xc] = u32x2{rx0[2], rx0[3]};
        sm.k.sa[buf][0][xr1][xc] = u32x2{rx1[0], rx1[1]};
        sm.k.sa[buf][1][xr1][xc] = u32x2{rx1[2], rx1[3]};
        uint32_t* wlane = sm.k.ws[wave];
        if (w_ok) *reinterpret_cast<u32x4*>(wlane + lane * 4) = rw;
        __builtin_amdgcn_wave_barrier();
        const i32x2 b0 = decode_tile_b_fp8<K2>(wlane, win);
        const i32x2 b1 = decode_tile_b_fp8<K2>(wlane + TW, win);
        sm.k.sw[buf][wave][lane] = u32x4{static_cast<uint32_t>(b0[0]), static_cast<uint32_t>(b0[1]),
                                         static_cast<uint32_t>(b1[0]), static_cast<uint32_t>(b1[1])};
    };

    f32x8 acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[j][t] = f32x8{};

    auto rescale_acc = [&](int kb) {
        const float* sp = uniform_ptr(xa_blk + static_cast<long long>(kb - 1) * M);
        const float* sc = uniform_ptr(xa_blk + static_cast<long long>(kb) * M);
        const int r_tid = min(block_row0 + tid, M - 1);
        sm.k.s_rat[tid] = (*gl(sp + r_tid)) * __frcp_rn(*gl(sc + r_tid));
        lds_barrier();
        const int r_loc0 = wa * 64 + khalf * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const f32x8 rv = *reinterpret_cast<const f32x8*>(&sm.k.s_rat[r_loc0 + j * 16]);
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[j][t] = acc[j][t] * rv;
        }
    };

    auto mma_buf = [&](int buf) {
        u32x4 bw[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) bw[t] = sm.k.sw[buf][ww * 4 + t][lane];
        u32x4 vx0 = *reinterpret_cast<const u32x4*>(&sm.k.sa[buf][khalf][arow0 + 0][0]);
        u32x4 vx1 = *reinterpret_cast<const u32x4*>(&sm.k.sa[buf][khalf][arow0 + 16][0]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx0[0]), static_cast<int>(vx0[1])},
                i32x2{static_cast<int>(bw[t][0]), static_cast<int>(bw[t][1])}, acc[0][t]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx1[0]), static_cast<int>(vx1[1])},
                i32x2{static_cast<int>(bw[t][0]), static_cast<int>(bw[t][1])}, acc[1][t]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx0[2]), static_cast<int>(vx0[3])},
                i32x2{static_cast<int>(bw[t][2]), static_cast<int>(bw[t][3])}, acc[0][t]);
        }
        vx0 = *reinterpret_cast<const u32x4*>(&sm.k.sa[buf][khalf][arow0 + 32][0]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx1[2]), static_cast<int>(vx1[3])},
                i32x2{static_cast<int>(bw[t][2]), static_cast<int>(bw[t][3])}, acc[1][t]);
        }
        vx1 = *reinterpret_cast<const u32x4*>(&sm.k.sa[buf][khalf][arow0 + 48][0]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[2][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx0[0]), static_cast<int>(vx0[1])},
                i32x2{static_cast<int>(bw[t][0]), static_cast<int>(bw[t][1])}, acc[2][t]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[3][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx1[0]), static_cast<int>(vx1[1])},
                i32x2{static_cast<int>(bw[t][0]), static_cast<int>(bw[t][1])}, acc[3][t]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[2][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx0[2]), static_cast<int>(vx0[3])},
                i32x2{static_cast<int>(bw[t][2]), static_cast<int>(bw[t][3])}, acc[2][t]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[3][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                i32x2{static_cast<int>(vx1[2]), static_cast<int>(vx1[3])},
                i32x2{static_cast<int>(bw[t][2]), static_cast<int>(bw[t][3])}, acc[3][t]);
        }
    };

    fetch(0);
    stash(0);
    lds_barrier();

    for (int s = 0; s + 1 < steps; ++s) {
        const int buf = s & 1;
        if (s > 0 && (s & 3) == 0) {
            __builtin_amdgcn_sched_barrier(0);
            rescale_acc(s >> 2);
            __builtin_amdgcn_sched_barrier(0);
        }
        fetch(s + 1);
        __builtin_amdgcn_sched_barrier(0);
        mma_buf(buf);
        __builtin_amdgcn_sched_barrier(0);
        stash(buf ^ 1);
        lds_barrier();
    }
    mma_buf((steps - 1) & 1);
    lds_barrier();

    float sv[4];
    load4_f16(svh, col_base, sv);
    const float* xa_last = xa_blk + static_cast<long long>(nb_k - 1) * M;

#pragma unroll
    for (int half_wa = 0; half_wa < 2; ++half_wa) {
        if (half_wa * 128 >= cnt) break;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (half_wa * 128 + j * 16 >= cnt) break;
            if (half_wa > 0 || j > 0) lds_barrier();
            if ((wa >> 1) == half_wa) {
                const int rbase = (wa & 1) * 16 + 8 * khalf;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int col = ww * 64 + t * 16 + l15;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.epi[rbase + r][col] = acc[j][t][r];
                }
            }
            lds_barrier();
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int rloc = wave + 8 * p;
                const int row = (half_wa * 2 + (rloc >> 4)) * 64 + j * 16 + (rloc & 15);
                if (row < cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    const long long g_row = block_row0 + row;
                    const float sc = (*gl(xa_last + g_row)) * (kHadScale * kFp8InvWScale);
                    float o4[4] = {v[0] * sc * sv[0], v[1] * sc * sv[1], v[2] * sc * sv[2], v[3] * sc * sv[3]};
                    emit(g_row, col_base, o4, lane);
                }
            }
        }
    }
}
#endif

}  // namespace exl3
}  // namespace tf
