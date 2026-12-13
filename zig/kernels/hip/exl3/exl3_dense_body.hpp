#pragma once

// Shared cooperative 256T exact FP16 WMMA EXL3 dense tile (BM=256, BN=128, BK=16) for exl3_dense & exl3_dense_fused.

#include "exl3/exl3_common.hpp"

namespace tf {
namespace exl3 {

constexpr int kDenBM = 256;
constexpr int kGuBM = 128;
#if TF_DEVICE_WMMA_GFX12
constexpr int kGuPassBM = 128;
constexpr int kGuMT = 8;
#else
constexpr int kGuPassBM = 64;
constexpr int kGuMT = 4;
#endif
constexpr int kDenBK = 16;
constexpr int kDenLDA = kDenBK + 8;  // 24 halves = 48 bytes (zero bank conflicts)
constexpr int kDenEpiRows = 16;
constexpr int kDenLDE = 128 + 4;
constexpr int kDenBand = 4;
constexpr int kMaxGroup = 4;

__device__ __forceinline__ void band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = (b / (kDenBand * cols)) * kDenBand;
    const int in_band = b - first * cols;
    const int height = min(kDenBand, rows - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

// Cooperative 256T exact FP16 dense tile (BM=256, BN=128, BK=16): 16:1 WMMA/decode + L2-cached weights on gfx12.
template <int K2, typename EmitFn>
__device__ __forceinline__ void dense_tile_f16_core(const __half* xh, const uint32_t* T, long long stride_k,
                                                    long long stride_nb, const __half* svh, int block_row0,
                                                    int rows_end, int nb, int K, EmitFn&& emit) {
    constexpr int TW = 4 * K2;
    const int block_cnt = min(kDenBM, rows_end - block_row0);
    if (block_cnt <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int wave = tf::subwave_id(tid);
    const int lane = tid & 31;
    const uint32_t* t_base = uniform_ptr(T + static_cast<long long>(nb) * stride_nb);
    const int col_base = nb * 128 + 4 * lane;
    const int steps = K >> 4;
    const CompactWin<K2> win(lane);

#if TF_DEVICE_WMMA_GFX12
    constexpr int kTileWVec4 = K2;  // TW / 4 = K2 <= 16 u32x4 chunks per N-tile (<= 1 global_load_b128/lane)
    constexpr int kEpiRows = 32;
    union StageMem {
        struct {
            u32x4 sa[2][kDenBM][2];  // [buf][row][khalf ^ ((row>>2)&1)]: 16 KiB, 0-conflict store & load b128
            u32x4 sw[2][8][32];      // [buf][ntile][lane]: 8 KiB, decoded FP16 B frags (f16x8)
            uint32_t ws[8][TW];      // [wave][w]: 0.5..2 KiB wave-private raw trellis staging
        } k;
        float epi[kEpiRows][kDenLDE];  // 16.5 KiB (8 passes of 32 rows)
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int wa = uniform_i32(wave >> 1);  // 0..3: M-quarter (64 rows = 4 M-tiles)
    const int ww = uniform_i32(wave & 1);   // 0..1: N-half (64 cols = 4 N-tiles)
    const int khalf = lane >> 4, l15 = lane & 15;
    const bool w_ok = lane < kTileWVec4;
    const int wl = w_ok ? lane : 0;
    const uint32_t* w_base = t_base + wave * TW + wl * 4;

    const _Float16* x_base = reinterpret_cast<const _Float16*>(xh) + static_cast<long long>(block_row0) * K;
    const int xr0 = tid >> 1, xc = tid & 1;  // 256 rows x 32B = 512 coalesced u32x4 -> 2 branchless loads/thread
    const int xr1 = xr0 + 128;
    const int s_col = xc ^ ((xr0 >> 2) & 1);
    const int a_col = khalf ^ ((l15 >> 2) & 1);
    const int r0_c = min(xr0, block_cnt - 1);
    const int r1_c = min(xr1, block_cnt - 1);
    const u32x4* xsrc0 = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(r0_c) * K) + xc;
    const u32x4* xsrc1 = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(r1_c) * K) + xc;
    const int arow0 = wa * 64 + l15;

    u32x4 rx0, rx1, rw;

    auto fetch = [&](int s) {
        rx0 = *gl(xsrc0 + s * 2);
        rx1 = *gl(xsrc1 + s * 2);
        if (w_ok) {
            // Cached L2 load keeps 6-18 MiB trellis weights hot across all M-tiles on R9700's 64 MiB L2.
            const u32x4* wp = reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(s) * stride_k);
            rw = *gl(wp);
        }
    };

    auto stash = [&](int buf) {
        sm.k.sa[buf][xr0][s_col] = rx0;
        sm.k.sa[buf][xr1][s_col] = rx1;
        uint32_t* wlane = sm.k.ws[wave];
        if (w_ok) *reinterpret_cast<u32x4*>(wlane + lane * 4) = rw;
        __builtin_amdgcn_wave_barrier();
        sm.k.sw[buf][wave][lane] = __builtin_bit_cast(u32x4, decode_tile_b<K2>(wlane, win));
    };

    f32x8 acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[j][t] = f32x8{};

    auto mma_buf = [&](int buf) {
        f16x8 bw[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) bw[t] = __builtin_bit_cast(f16x8, sm.k.sw[buf][ww * 4 + t][lane]);
        f16x8 vx0 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 0][a_col]);
        f16x8 vx1 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 16][a_col]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, bw[t], acc[0][t]);
        vx0 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 32][a_col]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, bw[t], acc[1][t]);
        vx1 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 48][a_col]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[2][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, bw[t], acc[2][t]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[3][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, bw[t], acc[3][t]);
    };

    fetch(0);
    stash(0);
    lds_barrier();

    for (int s = 0; s + 1 < steps; ++s) {
        const int buf = s & 1;
        const int nbuf = buf ^ 1;
        fetch(s + 1);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (K2 == 10) {
            mma_buf(buf);
            __builtin_amdgcn_sched_barrier(0);
            stash(nbuf);
        } else {
            f16x8 bw[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) bw[t] = __builtin_bit_cast(f16x8, sm.k.sw[buf][ww * 4 + t][lane]);
            f16x8 vx0 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 0][a_col]);
            f16x8 vx1 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 16][a_col]);
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, bw[t], acc[0][t]);
            vx0 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 32][a_col]);
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, bw[t], acc[1][t]);
            // Overlap next-step LDS staging + trellis decode with j=2,3 WMMAs.
            sm.k.sa[nbuf][xr0][s_col] = rx0;
            sm.k.sa[nbuf][xr1][s_col] = rx1;
            uint32_t* wlane = sm.k.ws[wave];
            if (w_ok) *reinterpret_cast<u32x4*>(wlane + lane * 4) = rw;
            __builtin_amdgcn_wave_barrier();
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[2][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, bw[t], acc[2][t]);
            sm.k.sw[nbuf][wave][lane] = __builtin_bit_cast(u32x4, decode_tile_b<K2>(wlane, win));
            vx1 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 48][a_col]);
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[3][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, bw[t], acc[3][t]);
        }
        lds_barrier();
    }
    mma_buf((steps - 1) & 1);
    lds_barrier();

    float sv[4];
    load4_f16(svh, col_base, sv);

#pragma unroll
    for (int half_wa = 0; half_wa < 2; ++half_wa) {
        if (half_wa * 128 >= block_cnt) break;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (half_wa * 128 + j * 16 >= block_cnt) break;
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
                if (row < block_cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    emit(static_cast<long long>(block_row0 + row), col_base, o4, lane);
                }
            }
        }
    }
#else
    constexpr int kPassBM = 128;
    constexpr int kWWords = 8 * TW;
    constexpr int kWVec4 = kWWords / 4;
    union StageMem {
        struct {
            _Float16 xs[2][kPassBM * kDenLDA];
            uint32_t ws[2][kWWords];
        } k;
        float epi[32][kDenLDE];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int wa = (TF_WAVE == 64) ? (wave >> 2) : uniform_i32(wave >> 2);  // 0..1 (64 rows each)
    const int wn = (TF_WAVE == 64) ? (wave & 3) : uniform_i32(wave & 3);   // 0..3 (32 cols each)
    const int h = lane >> 4, c = lane & 15;
    const bool w_ok = tid < kWVec4;
    const int xr = tid >> 1, xc = tid & 1;

    for (int pass = 0; pass < 2; ++pass) {
        const int p0 = pass * kPassBM;
        if (p0 >= block_cnt) break;
        if (pass > 0) lds_barrier();
        const int row0 = block_row0 + p0;
        const int cnt = min(kPassBM, block_cnt - p0);
        const int m_tiles = (cnt + 15) >> 4;
        const _Float16* x_base = reinterpret_cast<const _Float16*>(xh) + static_cast<long long>(row0) * K;
        const bool ok = xr < cnt;
        const u32x4* xsrc = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(ok ? xr : 0) * K) + xc;
        u32x4 rx = u32x4{0, 0, 0, 0}, rw = u32x4{0, 0, 0, 0};

        auto fetch = [&](int s) {
            rx = ok ? *gl(xsrc + s * 2) : u32x4{0, 0, 0, 0};
            if (w_ok) {
                const u32x4* wp = reinterpret_cast<const u32x4*>(t_base + static_cast<long long>(s) * stride_k + tid * 4);
                rw = *gl(wp);
            }
        };
        auto stash = [&](int buf) {
            *reinterpret_cast<u32x4*>(sm.k.xs[buf] + xr * kDenLDA + xc * 8) = rx;
            if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        };

        f32x8 acc[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }

        fetch(0);
        stash(0);
        lds_barrier();
        for (int s = 0; s < steps; ++s) {
            const int buf = s & 1;
            const _Float16* xs = sm.k.xs[buf];
            const uint32_t* wt = sm.k.ws[buf] + wn * 2 * TW;
            const f16x8 b0 = decode_tile_b<K2>(wt, win);
            const f16x8 b1 = decode_tile_b<K2>(wt + TW, win);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (wa * 4 + i < m_tiles) {
                    mma_pair_16x16x16<kDenLDA>(xs, wa * 64 + 16 * i, 0, b0, b1, acc[i][0], acc[i][1], lane);
                }
            }
            if (s + 1 < steps) {
                fetch(s + 1);
                stash(buf ^ 1);
            }
            lds_barrier();
        }

        float sv[4];
        load4_f16(svh, col_base, sv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (16 * i >= cnt) break;
            if (i > 0) lds_barrier();
            const int rbase = wa * 16 + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = wn * 32 + j * 16 + c;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.epi[rbase + r][col] = acc[i][j][r];
            }
            lds_barrier();
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int rloc = wave + 8 * p;
                const int row = (rloc >> 4) * 64 + 16 * i + (rloc & 15);
                if (row < cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    emit(static_cast<long long>(row0 + row), col_base, o4, lane);
                }
            }
        }
    }
#endif
}

}  // namespace exl3
}  // namespace tf
