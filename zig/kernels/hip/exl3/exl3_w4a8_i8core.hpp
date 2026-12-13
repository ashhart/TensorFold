#pragma once

// Prepacked-B INT8 WMMA 256x128 core: 4x2 waves of 64x64, BK=32 double-buffered, same int32 sums as ptw1.

#include "exl3/exl3_w4a8_ptw1.hpp"

namespace tf {
namespace exl3 {

// A stage: 256 rows x 32 B; lane half h of rows r reads 16 B = k16 steps 0 and 1 of its 8-byte half.
__device__ __forceinline__ int i8c_a_off(int r, int h) { return r * 32 + 16 * (h ^ ((r >> 3) & 1)); }

// ptw1_run_epilogue overload for the 4x4 accumulator layout: identical fp32 math and stores, one 16-row tile at a time.
template <typename EpiMem, typename EmitFn>
__device__ __forceinline__ void ptw1_run_epilogue(const i32x8 (&acc)[4][4], EpiMem& e, const float (&sv)[4], int row0,
                                                 int cnt, int col_base, int wave, int lane, EmitFn&& emit) {
    const int wm = wave >> 1, wn = wave & 1, h = lane >> 4;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int i = 4 * g + ti;
            if (16 * i < cnt) {
                const int eb = i & 1;
                if (wm == g) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = wn * 64 + j * 16 + (lane & 15);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rr = 16 * i + 8 * h + r;
                            const float d = static_cast<float>(acc[ti][j][r]);
                            e.epi[eb][8 * h + r][col] = __builtin_fmaf(e.sc[rr], d, e.sm[rr]);
                        }
                    }
                }
                lds_barrier();
#pragma clang loop unroll(disable)
                for (int p = 0; p < 2; ++p) {
                    const int rloc = wave + 8 * p;
                    const int row = 16 * i + rloc;
                    if (row < cnt) {
                        const f32x4 u4 = *reinterpret_cast<const f32x4*>(&e.epi[eb][rloc][4 * lane]);
                        float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                        fwht128(v, lane);
                        float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                       v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                        emit(static_cast<long long>(row0 + row), col_base, o4, lane);
                    }
                }
            }
        }
    }
}

// 256M x 128N core over prepacked B (K2=16 frag layout, stride_k = (N/16)*64 words); needs K % 64 == 0.
template <typename EpiDispatch>
__device__ __forceinline__ void w4a8_i8core_256x128(const int8_t* xq, const float* x_scale, const float* x_sum,
                                                    const uint32_t* t_base, long long stride_k, const __half* svh,
                                                    int row0, int cnt, int nb, int K, EpiDispatch&& epi_dispatch) {
#if TF_DEVICE_WMMA_GFX12
    union StageMem {
        struct {
            int8_t xs[2][kPtwBM * 32];
            uint32_t ws[2][8 * 32 * 4];
        } k;
        struct {
            float epi[2][kW8EpiRows][kW8LDE];
            float sc[kPtwBM];
            float sm[kPtwBM];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 1, wn = wave & 1;
    const int n_k32 = K >> 5;

    // A fetch: thread t stages row t (both 16 B halves); B fetch: thread t loads lanes 2q, 2q+1 of one 16x16 tile.
    const int8_t* x_tile = uniform_ptr(xq + static_cast<long long>(row0) * K);
    const uint32_t xoff = static_cast<uint32_t>(min(tid, cnt - 1)) * static_cast<uint32_t>(K);
    const int b_ks = tid >> 7, b_j = (tid >> 4) & 7, b_q = tid & 15;
    const uint32_t* w_ptr = t_base + static_cast<long long>(b_ks) * stride_k + b_j * 64 + b_q * 4;
    const int b_lds0 = (b_j * 32 + 2 * b_q) * 4 + 2 * b_ks, b_lds1 = b_lds0 + 4;

    u32x4 rx0, rx1, rw;
    auto fetch_step = [&](int k32) {
        const int8_t* xcur = x_tile + xoff + static_cast<long long>(k32) * 32;
        rx0 = *gl(reinterpret_cast<const u32x4*>(xcur));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xcur + 16));
        rw = *gl(reinterpret_cast<const u32x4*>(w_ptr + static_cast<long long>(k32) * (2 * stride_k)));
    };
    auto stash_step = [&](int buf) {
        // Row tid: half 0 holds k16 bytes [0..8) of both steps, half 1 bytes [8..16).
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + i8c_a_off(tid, 0)) = u32x4{rx0[0], rx0[1], rx1[0], rx1[1]};
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + i8c_a_off(tid, 1)) = u32x4{rx0[2], rx0[3], rx1[2], rx1[3]};
        *reinterpret_cast<u32x2*>(sm.k.ws[buf] + b_lds0) = u32x2{rw[0], rw[1]};
        *reinterpret_cast<u32x2*>(sm.k.ws[buf] + b_lds1) = u32x2{rw[2], rw[3]};
    };

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    // Rows wm*64 + 16i + l15 share the swizzle bit of l15, so tile i is the lane base plus an immediate.
    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_lane = ((wn * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) {
        const int8_t* xa = sm.k.xs[buf] + a_lane;
        const uint32_t* wb = sm.k.ws[buf] + b_lane;
        u32x4 a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32x4 b = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const i32x2 bk = {static_cast<int>(b[2 * ks]), static_cast<int>(b[2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const i32x2 ak = {static_cast<int>(a[i][2 * ks]), static_cast<int>(a[i][2 * ks + 1])};
                    acc[i][j] = WmmaI8::mma(ak, bk, acc[i][j]);
                }
            }
        }
    };

    fetch_step(0);
    stash_step(0);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        compute_buf(0);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        compute_buf(1);
        if (k32 + 2 < n_k32) {
            stash_step(0);
            lds_barrier();
        }
    }
    lds_barrier();

    sm.e.sc[tid] = tid < cnt ? (kW8Scale * x_scale[row0 + tid]) : 0.f;
    sm.e.sm[tid] = tid < cnt ? (kW8Bias * x_sum[row0 + tid]) : 0.f;
    lds_barrier();

    const int col_base = nb * 128 + 4 * lane;
    float sv[4];
    load4_f16(svh, col_base, sv);
    epi_dispatch(acc, sm.e, sv, row0, cnt, col_base, wave, lane);
#else
    (void)xq, (void)x_scale, (void)x_sum, (void)t_base, (void)stride_k, (void)svh;
    (void)row0, (void)cnt, (void)nb, (void)K, (void)epi_dispatch;
    __builtin_trap();
#endif
}

}  // namespace exl3
}  // namespace tf
