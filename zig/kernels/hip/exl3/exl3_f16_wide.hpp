#pragma once

// Exact FP16 prepacked-B 256x256 BK=32 512T WMMA core and N-block-major grouped FP16 prepack on gfx1201.

#include "exl3/exl3_w4a8_i8wide.hpp"

namespace tf {
namespace exl3 {

struct Exl3F16PrepackGroupArgs {
    const uint32_t* t[kW8MaxGroup];
    uint32_t* b[kW8MaxGroup];
    long long stride_k[kW8MaxGroup];
    int n_nb[kW8MaxGroup];
    int n_k16;
    int count;
};

struct Exl3F16DenseMat {
    const __half* xh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int y_kind;
    int N;
};

struct Exl3F16DenseGroupArgs {
    Exl3F16DenseMat mats[kW8MaxGroup];
    int count;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

// Decodes 1..4 stored [K/16, N/16] trellises into N-block-major [N/128, K/16, 8, 32] exact f16x8 WMMA B fragments.
template <int K2>
__device__ __forceinline__ void prepack_f16_nb_group_body(const Exl3F16PrepackGroupArgs a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][TW];
    const int k16 = static_cast<int>(blockIdx.x);
    int nb = static_cast<int>(blockIdx.y);
    if (k16 >= a.n_k16) return;
    int sel = -1;
#pragma unroll
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m < a.count) {
            if (sel < 0 && nb < a.n_nb[m]) sel = m;
            else if (sel < 0) nb -= a.n_nb[m];
        }
    }
    if (sel < 0) return;
    const uint32_t* t_ptr = (sel == 0) ? a.t[0] : (sel == 1) ? a.t[1] : (sel == 2) ? a.t[2] : a.t[3];
    uint32_t* b_ptr = (sel == 0) ? a.b[0] : (sel == 1) ? a.b[1] : (sel == 2) ? a.b[2] : a.b[3];
    const long long sk = (sel == 0) ? a.stride_k[0] : (sel == 1) ? a.stride_k[1]
                       : (sel == 2) ? a.stride_k[2] : a.stride_k[3];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const long long snb = (sk == 8 * TW) ? static_cast<long long>(a.n_k16) * sk : static_cast<long long>(8 * TW);
    if (lane < K2) {
        const uint32_t* src = t_ptr + static_cast<long long>(k16) * sk +
                              static_cast<long long>(nb) * snb + wave * TW + lane * 4;
        *reinterpret_cast<u32x4*>(ws[wave] + lane * 4) =
            __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(src)));
    }
    __builtin_amdgcn_wave_barrier();
    const f16x8 b = decode_tile_b<K2>(ws[wave], CompactWin<K2>(lane));
    const long long dst_off = ((static_cast<long long>(nb) * a.n_k16 + k16) * 8 + wave) * 32 + lane;
    reinterpret_cast<u32x4*>(b_ptr)[dst_off] = __builtin_bit_cast(u32x4, b);
#else
    (void)a;
    __builtin_trap();
#endif
}

// 256M x 256N x 32K double-buffered exact FP16 WMMA core (512T = 4x4 waves of 64x64, 64 KiB LDS, N-block-major B). Emits the same per-output fp32 values as `dense_tile_f16_core`: `EmitFn(long long g_row, int col_base, o4, lane)`.
template <typename EmitFn>
__device__ __forceinline__ void f16_wide_tile_256x256_bk32(const __half* xh, const uint32_t* B, const __half* svh,
                                                           int row0, int cnt, int nb0, int nb1, bool has_nb1, int K,
                                                           EmitFn&& emit) {
#if TF_DEVICE_WMMA_GFX12
    union StageMem {
        struct {
            u32x4 sa[2][2][256][2];
            u32x4 sw[2][2][2][256];
        } k;
        float epi[2][64][128];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, khalf = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 2, wn = wave & 3;
    const int n_k16 = K >> 4;

    const int xr = tid >> 1, xc = tid & 1;
    const int s_col = xc ^ ((xr >> 2) & 1);
    const int a_col = khalf ^ ((l15 >> 2) & 1);
    const _Float16* x_base = reinterpret_cast<const _Float16*>(xh) + static_cast<long long>(row0) * K;
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(min(xr, cnt - 1)) * K) + xc;

    const int b_nb_sel = tid >> 8, b_t = tid & 255;
    const u32x4* w_base = uniform_ptr(reinterpret_cast<const u32x4*>(B) +
                                      static_cast<long long>(b_nb_sel ? nb1 : nb0) * n_k16 * 256) + b_t;

    u32x4 rx, rw;
    auto fetch16 = [&](int k16) {
        rx = *gl(xsrc + static_cast<long long>(k16) * 2);
        rw = *gl(w_base + static_cast<long long>(k16) * 256);
    };
    auto stash16 = [&](int buf, int s) {
        sm.k.sa[buf][s][xr][s_col] = rx;
        sm.k.sw[buf][s][b_nb_sel][b_t] = rw;
    };

    f32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f32x8{};

    const int arow0 = wm * 64 + l15;
    const int b_nb_w = wn >> 1;
    const int b_off = ((wn & 1) * 4) * 32 + lane;
    auto compute_sub = [&](int buf, int s) {
        f16x8 bw[4], av[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bw[j] = __builtin_bit_cast(f16x8, sm.k.sw[buf][s][b_nb_w][b_off + j * 32]);
#pragma unroll
        for (int i = 0; i < 4; ++i) av[i] = __builtin_bit_cast(f16x8, sm.k.sa[buf][s][arow0 + i * 16][a_col]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bw[j], acc[i][j]);
            }
        }
    };

    fetch16(0);
    stash16(0, 0);
    fetch16(1);
    stash16(0, 1);
    lds_barrier();
    for (int k16 = 0; k16 < n_k16; k16 += 4) {
        if (k16 + 2 < n_k16) fetch16(k16 + 2);
        compute_sub(0, 0);
        if (k16 + 2 < n_k16) {
            stash16(1, 0);
            fetch16(k16 + 3);
        }
        compute_sub(0, 1);
        if (k16 + 2 < n_k16) {
            stash16(1, 1);
            lds_barrier();
            if (k16 + 4 < n_k16) fetch16(k16 + 4);
            compute_sub(1, 0);
            if (k16 + 4 < n_k16) {
                stash16(0, 0);
                fetch16(k16 + 5);
            }
            compute_sub(1, 1);
            if (k16 + 4 < n_k16) {
                stash16(0, 1);
                lds_barrier();
            }
        }
    }
    lds_barrier();

    const int e_nb_sel = wave >> 3;
    const int e_w8 = wave & 7;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    float sv[4];
    load4_f16(svh, col_base, sv);
    const int w_swz = khalf << 4;
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        if (16 * ti >= cnt) break;
        if (ti > 0) lds_barrier();
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = wm * 16 + 8 * khalf + r;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = ((wn & 1) * 64 + j * 16 + l15) ^ w_swz;
                sm.epi[b_nb_w][rloc][col] = acc[ti][j][r];
            }
        }
        lds_barrier();
        if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
            for (int p = 0; p < 8; ++p) {
                const int rloc = e_w8 + 8 * p;
                const int row = (rloc >> 4) * 64 + 16 * ti + (rloc & 15);
                if (row < cnt) {
                    const int pcol = (4 * lane) ^ ((rloc & 8) << 1);
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[e_nb_sel][rloc][pcol]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    emit(static_cast<long long>(row0 + row), col_base, o4, lane);
                }
            }
        }
    }
#else
    (void)xh, (void)B, (void)svh, (void)row0, (void)cnt, (void)nb0, (void)nb1, (void)has_nb1, (void)K, (void)emit;
    __builtin_trap();
#endif
}

__device__ __forceinline__ void f16_wide_core_256x256_bk32(const Exl3F16DenseMat& mat, int row0, int cnt, int nb0,
                                                           int nb1, bool has_nb1, int K) {
    f16_wide_tile_256x256_bk32(mat.xh, mat.T, mat.svh, row0, cnt, nb0, nb1, has_nb1, K,
                               [&](long long g_row, int col_base, const float (&o4)[4], int) {
                                   ptw1_store4_nt(mat.y, mat.y_kind, g_row * mat.N + col_base, o4);
                               });
}

}  // namespace exl3
}  // namespace tf
