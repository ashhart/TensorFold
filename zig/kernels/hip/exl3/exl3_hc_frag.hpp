#pragma once

// Short-prompt gfx12 hc_down_gates: one wave per 16x16 output, so a 64-row prompt spreads over 17 waves, not 2 WGs.

#include "exl3/exl3_hc_w12.hpp"

namespace {

template <bool F16W> struct HcFragOp { using T = bf16x8; };
template <> struct HcFragOp<true> { using T = f16x8; };

constexpr int kHcFragRing = 8;
constexpr int kHcFragScale = 8192;

// Short-prompt hc_down_gates: one wave per 16x16 output streaming A/W via an 8-deep register ring with norm in LDS.
template <bool F16W, int KIND, bool NORM>
__device__ __forceinline__ void hc_down_gates_frag_body(const Exl3HcDownArgs& a, float* s_sc) {
#if TF_DEVICE_WMMA_GFX12
    using V = typename HcFragOp<F16W>::T;
    const int lane = threadIdx.x & 31;
    const int m0 = a.m0 + static_cast<int>(blockIdx.y) * 16;
    const int cnt = min(16, min(a.M, a.m0 + a.m_count) - m0);
    if (cnt <= 0) return;
    constexpr bool do_norm = NORM;
    if (do_norm) {
        for (int i = threadIdx.x; i < a.streams * a.hidden / 4; i += blockDim.x) {
            reinterpret_cast<f32x4*>(s_sc)[i] = *gl(reinterpret_cast<const f32x4*>(a.scale) + i);
        }
        hc_lds_sync();
    }
    const int frag = static_cast<int>(blockIdx.x) * 4 + uniform_i32(static_cast<int>(threadIdx.x) >> 5);
    const int n_low = (a.low + 15) / 16;
    const bool inj = frag == n_low;
    if (frag > n_low || (inj && a.inject == nullptr)) return;

    const int row = lane & 15, kh = lane >> 4;
    const int W = a.streams * a.hidden;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : W);
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.hidden));
    const int sps = a.hidden / 16;
    const int steps = a.streams * sps;
    float rvs[kHcDownMaxInj];
#pragma unroll
    for (int st = 0; st < kHcDownMaxInj; ++st) {
        rvs[st] = 1.f;
        if (st < a.streams && do_norm && row < cnt) {
            const long long grow = m0 + row;
            rvs[st] = compute_rinv(a.part_sq, grow, st, a.streams, a.nb_h, a.hidden, a.eps);
            if (blockIdx.x == 0 && frag == 0 && kh == 0 && a.rinv_out != nullptr) a.rinv_out[grow * a.streams + st] = rvs[st];
        }
    }

    const uint16_t* asrc = static_cast<const uint16_t*>(a.h) + static_cast<long long>(m0 + min(row, cnt - 1)) * h_rs + kh * 8;
    const int wrow = inj ? a.low + min(row, a.streams - 1) : min(frag * 16 + row, a.low - 1);
    const uint16_t* bsrc = a.w + static_cast<long long>(wrow) * W + kh * 8;
    const float* ssrc = s_sc + kh * 8;

    u32x4 ra[kHcFragRing], rb[kHcFragRing];
    const uint16_t* a_cur = asrc;
    const uint16_t* b_cur = bsrc;
    const long long a_st_jump = h_ss - a.hidden;
    int f_tk = 0, f_t = 0;
    auto fetch_next = [&](int j) {
        ra[j] = *gl(reinterpret_cast<const u32x4*>(a_cur));
        rb[j] = *gl(reinterpret_cast<const u32x4*>(b_cur));
        if (f_t + 1 < steps) {
            ++f_t;
            b_cur += 16;
            a_cur += 16;
            if (++f_tk == sps) {
                f_tk = 0;
                a_cur += a_st_jump;
            }
        }
    };

    f32x8 acc = f32x8{};
#pragma unroll
    for (int j = 0; j < kHcFragRing; ++j) fetch_next(j);
    int c_st = 0, c_tk = 0;
    for (int t0 = 0; t0 < steps; t0 += kHcFragRing) {
        float rv = rvs[0];
#pragma unroll
        for (int q = 1; q < kHcDownMaxInj; ++q) rv = (c_st == q) ? rvs[q] : rv;
#pragma unroll
        for (int j = 0; j < kHcFragRing; ++j) {
            f32x4 s0 = f32x4{1.f, 1.f, 1.f, 1.f}, s1 = s0;
            if (do_norm) {
                s0 = *reinterpret_cast<const f32x4*>(ssrc + (t0 + j) * 16);
                s1 = *reinterpret_cast<const f32x4*>(ssrc + (t0 + j) * 16 + 4);
            }
            const u32x4 av = cvt_raw8_to_w<F16W>(ra[j], KIND, rv, s0, s1, do_norm);
            const V va = *reinterpret_cast<const V*>(&av);
            const V vb = *reinterpret_cast<const V*>(&rb[j]);
            if constexpr (F16W) {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
            } else {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
            }
            fetch_next(j);
        }
        c_tk += kHcFragRing;
        while (c_tk >= sps) {
            c_tk -= sps;
            ++c_st;
        }
    }

    const float denom = static_cast<float>(a.streams);
    if (inj) {
        if (row < a.streams) hc_down_emit_inject(a, m0, cnt, 8 * kh, row, denom, acc);
    } else {
        hc_down_emit_low<F16W>(a, m0, cnt, 8 * kh, frag * 16 + row, denom, acc);
    }
#else
    (void)a;
    (void)s_sc;
    __builtin_trap();
#endif
}

// Activation kind and on-the-fly norm become compile-time so the ring loop stays straight-line.
template <bool F16W>
__device__ __forceinline__ void hc_down_gates_frag(const Exl3HcDownArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ __attribute__((aligned(16))) float s_sc[kHcFragScale];
    const bool norm = a.part_sq != nullptr;
    if (a.kind == 2) {
        if (norm) hc_down_gates_frag_body<F16W, 2, true>(a, s_sc); else hc_down_gates_frag_body<F16W, 2, false>(a, s_sc);
    } else {
        if (norm) hc_down_gates_frag_body<F16W, 1, true>(a, s_sc); else hc_down_gates_frag_body<F16W, 1, false>(a, s_sc);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace
