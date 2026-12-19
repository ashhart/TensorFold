#pragma once

// Fused gfx12 F16-exact (2-term BF16 split WMMA, 64x256x16) router + DPP exact top-k + softmax + shared sigmoid.

#include "exl3/exl3_hc_helpers.hpp"

namespace {

constexpr int kRtBM = 64;
constexpr int kRtBN = 256;
constexpr int kRtBK = 16;
constexpr int kRtEpiRows = 16;
constexpr int kRtLogLd = kRtBN + 4;

__device__ __forceinline__ int rt_swiz16_c8(int r, int c8) { return r * kRtBK + ((c8 ^ (r & 1)) * 8); }
__device__ __forceinline__ int rt_swiz16_c4(int r, int c4) {
    return r * kRtBK + (((c4 >> 1) ^ (r & 1)) * 8) + (c4 & 1) * 4;
}
__device__ __forceinline__ int rt_swiz32_c8(int r, int c8) { return r * 32 + ((c8 ^ (r & 3)) * 8); }

__device__ __forceinline__ u32x2 pack4_bf16_exact(f32x4 f) {
    const uint32_t u0 = __float_as_uint(f[0]), u1 = __float_as_uint(f[1]);
    const uint32_t u2 = __float_as_uint(f[2]), u3 = __float_as_uint(f[3]);
    return u32x2{__builtin_amdgcn_perm(u1, u0, 0x07060302u), __builtin_amdgcn_perm(u3, u2, 0x07060302u)};
}

__device__ __forceinline__ void wave_argmax_f32(float& bv, int& bi) {
#if defined(__GFX11__) || defined(__GFX12__)
    auto step = [&](auto xchg) {
        const float ov = __uint_as_float(xchg(__float_as_uint(bv)));
        const int oi = static_cast<int>(xchg(static_cast<uint32_t>(bi)));
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); });
#else
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(bv, m, 32);
        const int oi = __shfl_xor(bi, m, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
#endif
}

struct Exl3RouterSelectArgs {
    const void* x;           // [M, K] bf16 (kind=2)
    const float* rows32;     // [experts + 1, K] fp32 router weights (last row is shared gate)
    const uint16_t* rows16;  // unused (kept for ABI stability; always reads exact fp32 rows32)
    int* pick;               // [M, pick_stride] int32 routed expert ids (+ experts if pick_stride > top_k)
    float* wts;              // [M, wts_stride] fp32 softmax weights (+ shared sigmoid if wts_stride > top_k)
    float* shared_wt;        // [M] fp32 optional separate shared sigmoid output (or nullptr)
    int kind;                // 2: bf16
    int M;
    int K;
    int experts;             // 1..256
    int top_k;               // 1..31
    int pick_stride;
    int wts_stride;
    int m0;
    int m_count;
};

// Exact 16-bit FP32 -> 2x BF16 decomposition (w0 + w1 == w bit-exactly for all finite normal F16/BF16 weights).
__device__ __forceinline__ void split4_f32_to_bf16x2(f32x4 f, u32x2& o0, u32x2& o1) {
    uint16_t u0[4], u1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = f[i];
        const uint16_t h0 = tf::exl3::bf16_bits(v);
        const float r1 = v - __uint_as_float(static_cast<uint32_t>(h0) << 16);
        u0[i] = h0;
        u1[i] = tf::exl3::bf16_bits(r1);
    }
    o0 = u32x2{static_cast<uint32_t>(u0[0]) | (static_cast<uint32_t>(u0[1]) << 16),
               static_cast<uint32_t>(u0[2]) | (static_cast<uint32_t>(u0[3]) << 16)};
    o1 = u32x2{static_cast<uint32_t>(u1[0]) | (static_cast<uint32_t>(u1[1]) << 16),
               static_cast<uint32_t>(u1[2]) | (static_cast<uint32_t>(u1[3]) << 16)};
}

__device__ __forceinline__ void split8_f32_to_bf16x2(f32x4 lo, f32x4 hi, bf16x8& b0, bf16x8& b1) {
    u32x2 l0, l1, h0, h1;
    split4_f32_to_bf16x2(lo, l0, l1);
    split4_f32_to_bf16x2(hi, h0, h1);
    b0 = __builtin_bit_cast(bf16x8, u32x4{l0[0], l0[1], h0[0], h0[1]});
    b1 = __builtin_bit_cast(bf16x8, u32x4{l1[0], l1[1], h1[0], h1[1]});
}

__device__ __forceinline__ void router_select_epilogue(const Exl3RouterSelectArgs& a,
                                                       float (&slog)[kRtEpiRows][kRtLogLd], const float (&sh_log)[kRtBM],
                                                       const f32x8 (&acc)[2][4], int m0, int cnt, int wr, int wc,
                                                       int wave, int lane, int h, int c) {
    auto select_16 = [&](int rp) {
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            if (rp + rloc >= cnt) continue;
            const long long grow = m0 + rp + rloc;
            float v0 = (lane < a.experts) ? slog[rloc][lane] : -__builtin_inff();
            float v1 = (lane + 32 < a.experts) ? slog[rloc][lane + 32] : -__builtin_inff();
            float v2 = (lane + 64 < a.experts) ? slog[rloc][lane + 64] : -__builtin_inff();
            float v3 = (lane + 96 < a.experts) ? slog[rloc][lane + 96] : -__builtin_inff();
            float v4 = (lane + 128 < a.experts) ? slog[rloc][lane + 128] : -__builtin_inff();
            float v5 = (lane + 160 < a.experts) ? slog[rloc][lane + 160] : -__builtin_inff();
            float v6 = (lane + 192 < a.experts) ? slog[rloc][lane + 192] : -__builtin_inff();
            float v7 = (lane + 224 < a.experts) ? slog[rloc][lane + 224] : -__builtin_inff();
            float my_v = -__builtin_inff();
            int my_i = 0;
            for (int k = 0; k < a.top_k; ++k) {
                float bv = v0;
                int bi = lane;
                auto upd = [&](float val, int idx) {
                    if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
                };
                upd(v1, lane + 32); upd(v2, lane + 64); upd(v3, lane + 96);
                upd(v4, lane + 128); upd(v5, lane + 160); upd(v6, lane + 192); upd(v7, lane + 224);
                wave_argmax_f32(bv, bi);
                if (lane == k) { my_v = bv; my_i = bi; }
                if (lane == bi) v0 = -__builtin_inff(); if (lane + 32 == bi) v1 = -__builtin_inff();
                if (lane + 64 == bi) v2 = -__builtin_inff(); if (lane + 96 == bi) v3 = -__builtin_inff();
                if (lane + 128 == bi) v4 = -__builtin_inff(); if (lane + 160 == bi) v5 = -__builtin_inff();
                if (lane + 192 == bi) v6 = -__builtin_inff(); if (lane + 224 == bi) v7 = -__builtin_inff();
            }
            const float top0 = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(my_v)), 0)));
            const float my_ex = (lane < a.top_k) ? expf(my_v - top0) : 0.f;
            const float total = wave_sum_f32(my_ex);
            if (lane < a.top_k) {
                a.pick[grow * a.pick_stride + lane] = my_i;
                a.wts[grow * a.wts_stride + lane] = bf16_round_fast(my_ex / total);
            }
            if (lane == 0) {
                const float g = bf16_round_fast(sh_log[rp + rloc]);
                const float sw = bf16_round_fast(1.f / (1.f + expf(-g)));
                if (a.pick_stride > a.top_k) a.pick[grow * a.pick_stride + a.top_k] = a.experts;
                if (a.wts_stride > a.top_k) a.wts[grow * a.wts_stride + a.top_k] = sw;
                if (a.shared_wt != nullptr) a.shared_wt[grow] = sw;
            }
        }
    };
    auto run_pass = [&](int tw, int rp, const f32x8 (&row_acc)[4]) {
        if (rp >= cnt) return;
        hc_lds_sync();
        if (wr == tw) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wc * 64 + 16 * j + c;
#pragma unroll
                for (int e = 0; e < 8; ++e) slog[8 * h + e][col] = row_acc[j][e];
            }
        }
        hc_lds_sync();
        select_16(rp);
    };
    run_pass(0, 0, acc[0]);
    run_pass(0, 16, acc[1]);
    run_pass(1, 32, acc[0]);
    run_pass(1, 48, acc[1]);
}

__device__ __forceinline__ void router_select_body(const Exl3RouterSelectArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int by = static_cast<int>(blockIdx.y);
    const int m0 = a.m0 + by * kRtBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kRtBM, rows_end - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct {
            uint16_t xs[kRtBM * kRtBK];
            uint16_t ws[2][kRtBN * kRtBK];
        } k;
        struct {
            float slog[kRtEpiRows][kRtLogLd];
            float sh_log[kRtBM];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const int h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 2, c4 = tid & 3;
    const int steps = a.K / kRtBK;

    const int x_rloc = min(r0, cnt - 1);
    const u32x2* xsrc = reinterpret_cast<const u32x2*>(
                            static_cast<const uint16_t*>(a.x) + static_cast<long long>(m0 + x_rloc) * a.K) +
                        c4;
    const float* w_sh = a.rows32 + static_cast<long long>(a.experts) * a.K;
    const bool load_sh = (wc == 0) && (c == 0);

    f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f32x8{};
    f32x8 sh_acc[2] = {f32x8{}, f32x8{}};

    u32x2 rx;
    f32x4 rw[4];
    f32x4 sh_lo{}, sh_hi{};
    auto fetch = [&](int step) {
        const int koff = step * kRtBK + c4 * 4;
        rx = *gl(xsrc + step * 4);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e_idx = min(r0 + 64 * q, a.experts - 1);
            rw[q] = *gl(reinterpret_cast<const f32x4*>(a.rows32 + static_cast<long long>(e_idx) * a.K + koff));
        }
        if (load_sh) {
            const float* sp = w_sh + step * kRtBK + h * 8;
            sh_lo = *gl(reinterpret_cast<const f32x4*>(sp));
            sh_hi = *gl(reinterpret_cast<const f32x4*>(sp + 4));
        }
    };
    auto stash = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        *reinterpret_cast<u32x2*>(sm.k.xs + rt_swiz16_c4(r0, c4)) = rx;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + 64 * q;
            const int off = rt_swiz16_c4(r, c4);
            if (r < a.experts) {
                u32x2 w0, w1;
                split4_f32_to_bf16x2(rw[q], w0, w1);
                *reinterpret_cast<u32x2*>(sm.k.ws[0] + off) = w0;
                *reinterpret_cast<u32x2*>(sm.k.ws[1] + off) = w1;
            } else {
                const u32x2 z{0, 0};
                *reinterpret_cast<u32x2*>(sm.k.ws[0] + off) = z;
                *reinterpret_cast<u32x2*>(sm.k.ws[1] + off) = z;
            }
        }
    };

    const int arow = wr * 32 + c;
    const int bcol = wc * 64 + c;
    fetch(0);
    stash();
    hc_lds_sync();
    for (int step = 0; step < steps; ++step) {
        bf16x8 sb0{}, sb1{};
        if (load_sh) split8_f32_to_bf16x2(sh_lo, sh_hi, sb0, sb1);
        if (step + 1 < steps) fetch(step + 1);
        const bf16x8 a0 = *reinterpret_cast<const bf16x8*>(sm.k.xs + rt_swiz16_c8(arow, h));
        const bf16x8 a1 = *reinterpret_cast<const bf16x8*>(sm.k.xs + rt_swiz16_c8(arow + 16, h));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int boff = rt_swiz16_c8(bcol + 16 * j, h);
            const bf16x8 b0 = *reinterpret_cast<const bf16x8*>(sm.k.ws[0] + boff);
            const bf16x8 b1 = *reinterpret_cast<const bf16x8*>(sm.k.ws[1] + boff);
            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][j]);
            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][j]);
            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc[0][j]);
            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc[1][j]);
        }
        if (wc == 0) {
            sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, sb0, sh_acc[0]);
            sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, sb0, sh_acc[1]);
            sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, sb1, sh_acc[0]);
            sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, sb1, sh_acc[1]);
        }
        if (step + 1 < steps) {
            hc_lds_sync();
            stash();
            hc_lds_sync();
        }
    }
    hc_lds_sync();

    if (load_sh) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.e.sh_log[wr * 32 + 8 * h + e] = sh_acc[0][e];
            sm.e.sh_log[wr * 32 + 16 + 8 * h + e] = sh_acc[1][e];
        }
    }
    router_select_epilogue(a, sm.e.slog, sm.e.sh_log, acc, m0, cnt, wr, wc, wave, lane, h, c);
#else
    (void)a;
    __builtin_trap();
#endif
}

// 1-term BF16-exact WMMA router (64x256x32, reads exact BF16 rows32 directly, 0 extra VRAM, K % 32 == 0).
__device__ __forceinline__ void router_select_bf16_body(const Exl3RouterSelectArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int by = static_cast<int>(blockIdx.y);
    const int m0 = a.m0 + by * kRtBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kRtBM, rows_end - m0);
    if (cnt <= 0) return;

    union StageMem {
        struct { uint16_t xs[kRtBM * 32]; uint16_t ws[kRtBN * 32]; } k;
        struct { float slog[kRtEpiRows][kRtLogLd]; float sh_log[kRtBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int wr = wave >> 2, wc = wave & 3, h = lane >> 4, c = lane & 15;
    const int r0 = tid >> 2, c8 = tid & 3, steps = a.K / 32;
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(
                            static_cast<const uint16_t*>(a.x) + static_cast<long long>(m0 + min(r0, cnt - 1)) * a.K) + c8;
    const float* w_sh = a.rows32 + static_cast<long long>(a.experts) * a.K;
    const bool load_sh = (wc == 0) && (c == 0);

    f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f32x8{};
    f32x8 sh_acc[2] = {f32x8{}, f32x8{}};

    u32x4 rx;
    f32x4 rw[8];
    bf16x8 sh0{}, sh1{};
    auto fetch = [&](int step) {
        const int koff = step * 32 + c8 * 8;
        rx = *gl(xsrc + step * 4);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float* p = a.rows32 + static_cast<long long>(min(r0 + 64 * q, a.experts - 1)) * a.K + koff;
            rw[2 * q] = *gl(reinterpret_cast<const f32x4*>(p));
            rw[2 * q + 1] = *gl(reinterpret_cast<const f32x4*>(p + 4));
        }
        if (load_sh) {
            const float* sp = w_sh + step * 32 + h * 8;
            const u32x2 a0 = pack4_bf16_exact(*gl(reinterpret_cast<const f32x4*>(sp)));
            const u32x2 a1 = pack4_bf16_exact(*gl(reinterpret_cast<const f32x4*>(sp + 4)));
            const u32x2 b0 = pack4_bf16_exact(*gl(reinterpret_cast<const f32x4*>(sp + 16)));
            const u32x2 b1 = pack4_bf16_exact(*gl(reinterpret_cast<const f32x4*>(sp + 20)));
            sh0 = __builtin_bit_cast(bf16x8, u32x4{a0[0], a0[1], a1[0], a1[1]});
            sh1 = __builtin_bit_cast(bf16x8, u32x4{b0[0], b0[1], b1[0], b1[1]});
        }
    };
    auto stash = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        *reinterpret_cast<u32x4*>(sm.k.xs + rt_swiz32_c8(r0, c8)) = rx;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + 64 * q, off = rt_swiz32_c8(r, c8);
            if (r < a.experts) {
                const u32x2 l0 = pack4_bf16_exact(rw[2 * q]), h0 = pack4_bf16_exact(rw[2 * q + 1]);
                *reinterpret_cast<u32x4*>(sm.k.ws + off) = u32x4{l0[0], l0[1], h0[0], h0[1]};
            } else {
                *reinterpret_cast<u32x4*>(sm.k.ws + off) = u32x4{0, 0, 0, 0};
            }
        }
    };

    const int arow = wr * 32 + c, bcol = wc * 64 + c;
    fetch(0);
    stash();
    hc_lds_sync();
    for (int step = 0; step < steps; ++step) {
        const bf16x8 cur_sh0 = sh0, cur_sh1 = sh1;
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 2 + h;
            const bf16x8 a0 = *reinterpret_cast<const bf16x8*>(sm.k.xs + rt_swiz32_c8(arow, kc));
            const bf16x8 a1 = *reinterpret_cast<const bf16x8*>(sm.k.xs + rt_swiz32_c8(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bf16x8 b0 = *reinterpret_cast<const bf16x8*>(sm.k.ws + rt_swiz32_c8(bcol + 16 * j, kc));
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][j]);
            }
            if (wc == 0) {
                const bf16x8 sb = ks ? cur_sh1 : cur_sh0;
                sh_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, sb, sh_acc[0]);
                sh_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, sb, sh_acc[1]);
            }
        }
        if (step + 1 < steps) { hc_lds_sync(); stash(); hc_lds_sync(); }
    }
    hc_lds_sync();

    if (load_sh) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.e.sh_log[wr * 32 + 8 * h + e] = sh_acc[0][e];
            sm.e.sh_log[wr * 32 + 16 + 8 * h + e] = sh_acc[1][e];
        }
    }
    router_select_epilogue(a, sm.e.slog, sm.e.sh_log, acc, m0, cnt, wr, wc, wave, lane, h, c);
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace

#if TF_DEVICE_WMMA_GFX12
#define TF_RT_2WG_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_RT_2WG_LB __launch_bounds__(256)
#endif

extern "C" __global__ void TF_RT_2WG_LB
tf_exl3_router_select(const Exl3RouterSelectArgs a) {
    router_select_body(a);
}

extern "C" __global__ void TF_RT_2WG_LB
tf_exl3_router_select_bf16(const Exl3RouterSelectArgs a) {
    router_select_bf16_body(a);
}
#undef TF_RT_2WG_LB
