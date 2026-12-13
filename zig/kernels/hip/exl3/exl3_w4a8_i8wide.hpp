#pragma once

// Wide prepacked-B INT8 WMMA cores (256x256 BK=64 512T & 256x128 BK=32 256T) and N-block-major grouped prepack.

#include "exl3/exl3_w4a8_i8core.hpp"

namespace tf {
namespace exl3 {

struct Exl3W4A8PrepackGroupArgs {
    const uint32_t* t[kW8MaxGroup];
    uint32_t* q[kW8MaxGroup];
    long long stride_k[kW8MaxGroup];
    int n_nb[kW8MaxGroup];
    int n_k32;
    int count;
};

__device__ __forceinline__ void ptw1_store4_nt(void* dst, int kind, long long off, const float (&o)[4]) {
    if (kind == 2) {
        const uint32_t lo = static_cast<uint32_t>(bf16_bits(o[0])) | (static_cast<uint32_t>(bf16_bits(o[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(bf16_bits(o[2])) | (static_cast<uint32_t>(bf16_bits(o[3])) << 16);
        __builtin_nontemporal_store(u32x2{lo, hi}, reinterpret_cast<u32x2*>(static_cast<uint16_t*>(dst) + off));
    } else {
        store4_out(dst, kind, off, o);
    }
}

// Decodes up to 4 stored [K/16, N/16] trellises into N-block-major [N/128, K/32, 8, 32, 4] uint8 B fragments.
template <int K2>
__device__ __forceinline__ void prepack_nb_group_body(const Exl3W4A8PrepackGroupArgs a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][2][TW];
    const int k32 = static_cast<int>(blockIdx.x);
    int nb = static_cast<int>(blockIdx.y);
    if (k32 >= a.n_k32) return;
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
    uint32_t* q_ptr = (sel == 0) ? a.q[0] : (sel == 1) ? a.q[1] : (sel == 2) ? a.q[2] : a.q[3];
    const long long sk = (sel == 0) ? a.stride_k[0] : (sel == 1) ? a.stride_k[1]
                       : (sel == 2) ? a.stride_k[2] : a.stride_k[3];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int ks_l = lane >> 4;
    const int q4 = lane & 15;
    const long long snb = (sk == 8 * TW) ? static_cast<long long>(2 * a.n_k32) * sk : static_cast<long long>(8 * TW);
    if (q4 < K2) {
        const uint32_t* src = t_ptr + static_cast<long long>(2 * k32 + ks_l) * sk +
                              static_cast<long long>(nb) * snb + wave * TW + q4 * 4;
        *reinterpret_cast<u32x4*>(ws[wave][ks_l] + q4 * 4) =
            __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(src)));
    }
    __builtin_amdgcn_wave_barrier();
    const CompactWin<K2> win(lane);
    const i32x2 b0 = decode_tile_b_u8<K2>(ws[wave][0], win);
    const i32x2 b1 = decode_tile_b_u8<K2>(ws[wave][1], win);
    const long long dst_off = ((static_cast<long long>(nb) * a.n_k32 + k32) * 8 + wave) * 128 + lane * 4;
    *reinterpret_cast<u32x4*>(q_ptr + dst_off) = u32x4{
        static_cast<uint32_t>(b0[0]), static_cast<uint32_t>(b0[1]),
        static_cast<uint32_t>(b1[0]), static_cast<uint32_t>(b1[1]),
    };
#else
    (void)a;
    __builtin_trap();
#endif
}

// 256M x 256N x 64K double-buffered W4A8 core (512T = 4x4 waves of 64x64, 64 KiB LDS, N-block-major B, K % 64 == 0). Emits the per-output fp32 values of the ptw1 cores: `EmitFn(long long g_row, int col_base, o4, lane)`.
template <typename EmitFn>
__device__ __forceinline__ void w4a8_i8wide_tile_256x256_bk64(const int8_t* xq, const float* x_scale,
                                                              const float* x_sum, const uint32_t* B, const __half* svh,
                                                              int row0, int cnt, int nb0, int nb1, bool has_nb1, int K,
                                                              EmitFn&& emit) {
#if TF_DEVICE_WMMA_GFX12
    union StageMem {
        struct {
            int8_t xs[2][2][256 * 32];
            uint32_t ws[2][2][2][1024];
        } k;
        struct {
            float epi[2][32][kW8LDE];
            float sc[256];
            float sm[256];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 2, wn = wave & 3;
    const int n_k32 = K >> 5;

    const int a_row = tid >> 1, a_half = tid & 1;
    const int8_t* x_tile = uniform_ptr(xq + static_cast<long long>(row0) * K);
    const uint32_t xoff = static_cast<uint32_t>(min(a_row, cnt - 1)) * static_cast<uint32_t>(K) +
                          static_cast<uint32_t>(a_half * 16);
    const int b_nb_sel = tid >> 8, b_t = tid & 255;
    const uint32_t* w_base = uniform_ptr(B + static_cast<long long>(b_nb_sel ? nb1 : nb0) * n_k32 * 1024) +
                             b_t * 4;

    u32x4 rx, rw;
    auto fetch32 = [&](int k32) {
        rx = *gl(reinterpret_cast<const u32x4*>(x_tile + xoff + static_cast<long long>(k32) * 32));
        rw = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(k32) * 1024));
    };
    auto stash32 = [&](int buf, int s) {
        *reinterpret_cast<u32x2*>(sm.k.xs[buf][s] + i8c_a_off(a_row, 0) + a_half * 8) = u32x2{rx[0], rx[1]};
        *reinterpret_cast<u32x2*>(sm.k.xs[buf][s] + i8c_a_off(a_row, 1) + a_half * 8) = u32x2{rx[2], rx[3]};
        *reinterpret_cast<u32x4*>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
    };

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_nb_w = wn >> 1;
    const int b_lane = (((wn & 1) * 4) * 32 + lane) * 4;
    auto compute_sub = [&](int buf, int s) {
        const int8_t* xa = sm.k.xs[buf][s] + a_lane;
        const uint32_t* wb = sm.k.ws[buf][s][b_nb_w] + b_lane;
        u32x4 a_reg[4], b_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
#pragma unroll
        for (int j = 0; j < 4; ++j) b_reg[j] = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i32x2 bk = {static_cast<int>(b_reg[j][2 * ks]), static_cast<int>(b_reg[j][2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const i32x2 ak = {static_cast<int>(a_reg[i][2 * ks]), static_cast<int>(a_reg[i][2 * ks + 1])};
                    acc[i][j] = WmmaI8::mma(ak, bk, acc[i][j]);
                }
            }
        }
    };

    fetch32(0);
    stash32(0, 0);
    fetch32(1);
    stash32(0, 1);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 4) {
        if (k32 + 2 < n_k32) fetch32(k32 + 2);
        compute_sub(0, 0);
        if (k32 + 2 < n_k32) {
            stash32(1, 0);
            fetch32(k32 + 3);
        }
        compute_sub(0, 1);
        if (k32 + 2 < n_k32) {
            stash32(1, 1);
            lds_barrier();
            if (k32 + 4 < n_k32) fetch32(k32 + 4);
            compute_sub(1, 0);
            if (k32 + 4 < n_k32) {
                stash32(0, 0);
                fetch32(k32 + 5);
            }
            compute_sub(1, 1);
            if (k32 + 4 < n_k32) {
                stash32(0, 1);
                lds_barrier();
            }
        }
    }
    lds_barrier();

    if (tid < 256) {
        sm.e.sc[tid] = tid < cnt ? (kW8Scale * x_scale[row0 + tid]) : 0.f;
        sm.e.sm[tid] = tid < cnt ? (kW8Bias * x_sum[row0 + tid]) : 0.f;
    }
    lds_barrier();

    const int e_nb_sel = wave >> 3;
    const int e_w8 = wave & 7;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    float sv[4];
    load4_f16(svh, col_base, sv);
#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if (half_wm * 128 >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (half_wm * 128 + 16 * ti >= cnt) break;
            if (half_wm > 0 || ti > 0) lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = (wn & 1) * 64 + j * 16 + l15;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rr = wm * 64 + 16 * ti + 8 * h + r;
                        sm.e.epi[b_nb_w][rbase + r][col] =
                            __builtin_fmaf(sm.e.sc[rr], static_cast<float>(acc[ti][j][r]), sm.e.sm[rr]);
                    }
                }
            }
            lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 4; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const int row = (half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15);
                    if (row < cnt) {
                        const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[e_nb_sel][rloc][4 * lane]);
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
#else
    (void)xq, (void)x_scale, (void)x_sum, (void)B, (void)svh, (void)row0, (void)cnt, (void)nb0, (void)nb1, (void)has_nb1,
        (void)K, (void)emit;
    __builtin_trap();
#endif
}

__device__ __forceinline__ void w4a8_i8core_256x256_bk64(const Exl3W4A8DenseMat& mat, int row0, int cnt, int nb0,
                                                         int nb1, bool has_nb1, int K) {
    w4a8_i8wide_tile_256x256_bk64(mat.xq, mat.x_scale, mat.x_sum, mat.T, mat.svh, row0, cnt, nb0, nb1, has_nb1, K,
                                  [&](long long g_row, int col_base, const float (&o4)[4], int) {
                                      ptw1_store4_nt(mat.y, mat.y_kind, g_row * mat.N + col_base, o4);
                                  });
}

// 256M x 128N x 32K double-buffered W4A8 core (256T = 4x2 waves of 64x64, 24 KiB LDS -> 2 WGs/CU, N-block-major B).
__device__ __forceinline__ void w4a8_i8core_256x128_bk32(const Exl3W4A8DenseMat& mat, int row0, int cnt, int nb,
                                                         int K) {
#if TF_DEVICE_WMMA_GFX12
    union StageMem {
        struct {
            int8_t xs[2][256 * 32];
            uint32_t ws[2][1024];
        } k;
        struct {
            float epi[32][kW8LDE];
            float sc[256];
            float sm[256];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 1, wn = wave & 1;
    const int n_k32 = K >> 5;

    const int8_t* x_tile = uniform_ptr(mat.xq + static_cast<long long>(row0) * K);
    const uint32_t xoff = static_cast<uint32_t>(min(tid, cnt - 1)) * static_cast<uint32_t>(K);
    const uint32_t* w_base = uniform_ptr(mat.T + static_cast<long long>(nb) * n_k32 * 1024) + tid * 4;

    u32x4 rx0, rx1, rw;
    auto fetch_step = [&](int k32) {
        const int8_t* xc = x_tile + xoff + static_cast<long long>(k32) * 32;
        rx0 = *gl(reinterpret_cast<const u32x4*>(xc));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xc + 16));
        rw = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(k32) * 1024));
    };
    auto stash_step = [&](int buf) {
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + i8c_a_off(tid, 0)) = u32x4{rx0[0], rx0[1], rx1[0], rx1[1]};
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + i8c_a_off(tid, 1)) = u32x4{rx0[2], rx0[3], rx1[2], rx1[3]};
        *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
    };

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_lane = ((wn * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) {
        const int8_t* xa = sm.k.xs[buf] + a_lane;
        const uint32_t* wb = sm.k.ws[buf] + b_lane;
        u32x4 a_reg[4], b_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
#pragma unroll
        for (int j = 0; j < 4; ++j) b_reg[j] = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i32x2 bk = {static_cast<int>(b_reg[j][2 * ks]), static_cast<int>(b_reg[j][2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const i32x2 ak = {static_cast<int>(a_reg[i][2 * ks]), static_cast<int>(a_reg[i][2 * ks + 1])};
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

    sm.e.sc[tid] = tid < cnt ? (kW8Scale * mat.x_scale[row0 + tid]) : 0.f;
    sm.e.sm[tid] = tid < cnt ? (kW8Bias * mat.x_sum[row0 + tid]) : 0.f;
    lds_barrier();

    const int col_base = nb * 128 + 4 * lane;
    float sv[4];
    load4_f16(mat.svh, col_base, sv);
#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if (half_wm * 128 >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (half_wm * 128 + 16 * ti >= cnt) break;
            if (half_wm > 0 || ti > 0) lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = wn * 64 + j * 16 + l15;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rr = wm * 64 + 16 * ti + 8 * h + r;
                        sm.e.epi[rbase + r][col] =
                            __builtin_fmaf(sm.e.sc[rr], static_cast<float>(acc[ti][j][r]), sm.e.sm[rr]);
                    }
                }
            }
            lds_barrier();
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int rloc = wave + 8 * p;
                const int row = (half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15);
                if (row < cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    ptw1_store4_nt(mat.y, mat.y_kind, static_cast<long long>(row0 + row) * mat.N + col_base, o4);
                }
            }
        }
    }
#else
    (void)mat, (void)row0, (void)cnt, (void)nb, (void)K;
    __builtin_trap();
#endif
}

}  // namespace exl3
}  // namespace tf
