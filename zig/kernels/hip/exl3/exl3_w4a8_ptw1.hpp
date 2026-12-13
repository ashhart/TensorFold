#pragma once

// High-throughput W4A8 INT8 WMMA 256x128 prefill core (gfx1201): wrapped-mirror LDS decode, unroll-2 K, double-buffered epilogue, MT=16, kGroupM=8, fused HC write.

#include "exl3/exl3_w4a8_common.hpp"

namespace tf {
namespace exl3 {

constexpr int kPtwBM = 256;
constexpr int kPtwMT = 16;
constexpr int kPtwGroupM = 8;

struct Exl3W4A8DenseHcArgs {
    const int8_t* xq;
    const float* x_scale;
    const float* x_sum;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* h;
    const void* inject;
    float* part_sq;
    int kind;
    int streams;
    int M;
    int K;
    int N;
    int m0;
    int m_count;
    int nb0;
    int h_row_stride;
    int h_stream_stride;
};

template <int K2>
constexpr int ptw1_tile_pad() {
    if constexpr (K2 == 8) return 4;
    if constexpr (K2 == 12 || K2 == 16) return 8;
    return 0;
}

// Fast decode of a 16x16 trellis tile from wrapped-mirror LDS into gfx12 i32x2 uint8 B-fragment. For K2 in {8, 12, 16}, each wave's TW words are followed by mirrored words 0..pad-1 so tw[hi0 + k] never wraps.
template <int K2>
__device__ __forceinline__ i32x2 decode_tile_b_u8_fast(const uint32_t* tw, const CompactWin<K2>& w) {
    constexpr int TW = CompactWin<K2>::TW;
    constexpr int RING = CompactWin<K2>::RING;
    constexpr int D = CompactWin<K2>::D;
    uint32_t p[4];
    if constexpr (K2 == 8) {
        const uint32_t* tp = tw + (w.s0 >> 5);
        const uint32_t r0 = tp[0];
        const uint32_t r1 = tp[1];
        const uint32_t r2 = tp[2];
        const uint32_t r3 = tp[3];
        const uint32_t r4 = tp[4];
        p[0] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        p[1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r1, r2, w.sh0));
        p[2] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r2, r3, w.sh0));
        p[3] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
    } else if constexpr (K2 == 12) {
        const uint32_t* tp = tw + (w.s0 >> 5);
        const bool hi_half = (w.s0 & 31) >= 16;
        const int sh1 = (w.sh0 + 16) & 31;
        const uint32_t r0 = tp[0];
        const uint32_t r1 = tp[1];
        const uint32_t r2 = tp[2];
        const uint32_t r3 = tp[3];
        p[0] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        p[1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(hi_half ? r2 : r1, hi_half ? r3 : r2, sh1));
        const uint32_t r4 = tp[4];
        const uint32_t r5 = tp[5];
        const uint32_t r6 = tp[6];
        p[2] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
        p[3] = decode_pair_s<D>(__builtin_amdgcn_alignbit(hi_half ? r5 : r4, hi_half ? r6 : r5, sh1));
    } else if constexpr (K2 == 16) {
        const uint32_t* tp = tw + (w.s0 >> 5);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t a0 = tp[4 * g];
            const uint32_t b0 = tp[4 * g + 1];
            const uint32_t a1 = tp[4 * g + 2];
            const uint32_t b1 = tp[4 * g + 3];
            p[2 * g] = decode_pair_s<D>(__builtin_amdgcn_alignbit(a0, b0, w.sh0));
            p[2 * g + 1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(a1, b1, w.sh0));
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t a[2], b[2];
            int sh[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                int s = w.s0 + 4 * K2 * (2 * g + t);
                if (s >= RING) s -= RING;
                const int o = s & 31;
                const int hi = s >> 5;
                const int next = hi + 1 == TW ? 0 : hi + 1;
                const int lo = o ? next : hi;
                sh[t] = (32 - o) & 31;
                a[t] = tw[hi];
                b[t] = tw[lo];
            }
            p[2 * g] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(a[0], b[0], sh[0]));
            p[2 * g + 1] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(a[1], b[1], sh[1]));
        }
        // The generic widths keep the u8 decode: the s decode spills the hc_k6/k10 kernels at the 192-VGPR cap.
        return i32x2{static_cast<int>(p[0] | (p[1] << 16)), static_cast<int>(p[2] | (p[3] << 16))};
    }
    return i32x2{pack_pair_s(p[0], p[1]), pack_pair_s(p[2], p[3])};
}

// L2-tiled block rasterization: kPtwGroupM M-tiles sweep each N-column together to maximize weight L2 reuse.
__device__ __forceinline__ void ptw1_band_tile(int& bx, int& by) {
    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    if (m_tiles <= 1 || n_tiles <= 1) {
        bx = static_cast<int>(blockIdx.x);
        by = static_cast<int>(blockIdx.y);
        return;
    }
    const int linear = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
    const int group_size = kPtwGroupM * n_tiles;
    const int group_id = linear / group_size;
    const int first_m = group_id * kPtwGroupM;
    const int group_m = min(kPtwGroupM, m_tiles - first_m);
    const int in_group = linear - group_id * group_size;
    by = first_m + (in_group % group_m);
    bx = in_group / group_m;
}

template <typename EpiMem, typename EmitFn>
__device__ __forceinline__ void ptw1_run_epilogue(const i32x8 (&dot)[kPtwMT], EpiMem& e, const float (&sv)[4],
                                                  int row0, int cnt, int col_base, int wave, int lane, EmitFn&& emit) {
    const int h = lane >> 4;
    const int col = wave * 16 + (lane & 15);
#pragma clang loop unroll(full)
    for (int i = 0; i < kPtwMT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 16 * i + 8 * h + r;
            e.epi[eb][8 * h + r][col] = __builtin_fmaf(e.sc[rr], static_cast<float>(dot[i][r]), e.sm[rr]);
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

// 256M x 128N x 32K W4A8 core (MT=16, TN=1, wrapped-mirror LDS, unroll-2 K, double-buffered epi, kGroupM=8).
template <int K2, bool NT_WEIGHTS, typename EpiDispatch>
__device__ __forceinline__ void w4a8_256x128_fast_core(const int8_t* xq, const float* x_scale, const float* x_sum,
                                                       const uint32_t* t_base, long long stride_k, const __half* svh,
                                                       int row0, int cnt, int nb, int K, EpiDispatch&& epi_dispatch) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWPad = ptw1_tile_pad<K2>();
    constexpr int kWStride = TW + kWPad;
    constexpr int kW16Words = 8 * kWStride;
    constexpr int kW32Words = 2 * kW16Words;
    constexpr int kWVecsPerWave = TW / 4;
    constexpr int kWVecsPerKs = 8 * kWVecsPerWave;
    constexpr int kW32Vec4 = 2 * kWVecsPerKs;
    constexpr int kPadVecs = kWPad / 4;
    union StageMem {
        struct {
            int8_t xs[2][kPtwBM * 32];
            uint32_t ws[2][kW32Words];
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
    const int lane = tid & 31;
    const int xc = tid & 1;
    const int xr_base = tid >> 1;
    const bool w_ok = (kW32Vec4 == 256) || (tid < kW32Vec4);
    const int wk_t = tid / kWVecsPerKs;
    const int in_ks = tid - wk_t * kWVecsPerKs;
    const int w_wave = in_ks / kWVecsPerWave;
    const int w_q = in_ks - w_wave * kWVecsPerWave;
    const int w_lds_off = (wk_t * 8 + w_wave) * kWStride + w_q * 4;
    const bool w_pad_ok = w_ok && (w_q < kPadVecs);
    const int w_rel = wk_t * static_cast<int>(stride_k) + in_ks * 4;
    const int n_k32 = K >> 5;

    const int8_t* x_tile = uniform_ptr(xq + static_cast<long long>(row0) * K);
    const uint32_t xoff0 = static_cast<uint32_t>(min(xr_base, cnt - 1)) * static_cast<uint32_t>(K) +
                           static_cast<uint32_t>(xc * 16);
    const uint32_t xoff1 = static_cast<uint32_t>(min(xr_base + 128, cnt - 1)) * static_cast<uint32_t>(K) +
                           static_cast<uint32_t>(xc * 16);

    u32x4 rx0 = u32x4{0, 0, 0, 0}, rx1 = u32x4{0, 0, 0, 0}, rw = u32x4{0, 0, 0, 0};
    auto fetch_step = [&](int k32) {
        const int8_t* xcur = x_tile + static_cast<long long>(k32) * 32;
        rx0 = *gl(reinterpret_cast<const u32x4*>(xcur + xoff0));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xcur + xoff1));
        if (w_ok) {
            const u32x4* wp = reinterpret_cast<const u32x4*>(
                t_base + static_cast<long long>(k32) * (2 * stride_k) + w_rel);
            if constexpr (NT_WEIGHTS) rw = __builtin_nontemporal_load(gl(wp));
            else rw = *gl(wp);
        }
    };
    auto stash_step = [&](int buf) {
        store_x32_swiz(sm.k.xs[buf], xr_base, xc, rx0);
        store_x32_swiz(sm.k.xs[buf], xr_base + 128, xc, rx1);
        if (w_ok) {
            if constexpr (kWPad == 0) {
                *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
            } else {
                *reinterpret_cast<u32x4*>(sm.k.ws[buf] + w_lds_off) = rw;
                if (w_pad_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + w_lds_off + TW) = rw;
            }
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    i32x8 dot[kPtwMT];
#pragma unroll
    for (int i = 0; i < kPtwMT; ++i) dot[i] = i32x8{};

    auto compute_buf = [&](int buf) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t* wt = sm.k.ws[buf] + ks * kW16Words + wave * kWStride;
            const i32x2 b0 = decode_tile_b_u8_fast<K2>(wt, win);
            i32x2 a_cur = WmmaI8::load_a32(sm.k.xs[buf], 0, ks, lane);
#pragma unroll
            for (int i = 0; i + 1 < kPtwMT; ++i) {
                const i32x2 a_nxt = WmmaI8::load_a32(sm.k.xs[buf], 16 * (i + 1), ks, lane);
                dot[i] = WmmaI8::mma(a_cur, b0, dot[i]);
                a_cur = a_nxt;
            }
            dot[kPtwMT - 1] = WmmaI8::mma(a_cur, b0, dot[kPtwMT - 1]);
        }
    };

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
    epi_dispatch(dot, sm.e, sv, row0, cnt, col_base, wave, lane);
#else
    (void)xq, (void)x_scale, (void)x_sum, (void)t_base, (void)stride_k, (void)svh;
    (void)row0, (void)cnt, (void)nb, (void)K, (void)epi_dispatch;
    __builtin_trap();
#endif
}

}  // namespace exl3
}  // namespace tf
