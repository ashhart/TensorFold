#pragma once

// Fast EXL3 W4A8 MoE helpers for gfx1201: 0-conflict double-buffered XOR epilogue, wrapped-mirror down core, R2 rot_in.

#include "exl3/exl3_w4a8_common.hpp"
#include "exl3/exl3_w4a8_down_fused.hpp"

namespace tf {
namespace exl3 {

template <int K2>
constexpr int w4a8_moe_pad() {
    if constexpr (K2 == 8) return 4;
    if constexpr (K2 == 10) return 8;
    return 0;
}

// Branchless wrapped-mirror trellis decode for K2=8 (5 words) and K2=10 (6 words) from padded LDS.
template <int K2>
__device__ __forceinline__ i32x2 w4a8_moe_decode_mirror(const uint32_t* tw, const CompactWin<K2>& w) {
    constexpr int D = CompactWin<K2>::D;
    uint32_t p[4];
    if constexpr (K2 == 8) {
        const uint32_t* tp = tw + (w.s0 >> 5);
        const uint32_t r0 = tp[0], r1 = tp[1], r2 = tp[2], r3 = tp[3], r4 = tp[4];
        p[0] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        p[1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r1, r2, w.sh0));
        p[2] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r2, r3, w.sh0));
        p[3] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
    } else if constexpr (K2 == 10) {
        const int h0 = w.s0 >> 5, o0 = w.s0 & 31;
        const uint32_t* tp = tw + h0;
        const uint32_t r0 = tp[0], r1 = tp[1], r2 = tp[2], r3 = tp[3], r4 = tp[4], r5 = tp[5];
        const bool c1 = (o0 >= 24), c2 = (o0 >= 16), c3 = (o0 >= 8);
        p[0] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r0, o0 ? r1 : r0, (32 - o0) & 31));
        p[1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(c1 ? r2 : r1, c1 ? (o0 == 24 ? r2 : r3) : r2, (24 - o0) & 31));
        p[2] = decode_pair_s<D>(__builtin_amdgcn_alignbit(c2 ? r3 : r2, c2 ? (o0 == 16 ? r3 : r4) : r3, (16 - o0) & 31));
        p[3] = decode_pair_s<D>(__builtin_amdgcn_alignbit(c3 ? r4 : r3, c3 ? (o0 == 8 ? r4 : r5) : r4, (8 - o0) & 31));
    } else {
        return decode_tile_b_u8<K2>(tw, w);
    }
    return i32x2{pack_pair_s(p[0], p[1]), pack_pair_s(p[2], p[3])};
}

#if TF_DEVICE_WMMA_GFX12
// Per-row BK=32 WMMA step using wrapped-mirror decode and STEP=2 active M-tile skipping.
template <class Op, int K2, int MT, int STEP = 2>
__device__ __forceinline__ void w4a8_step32_mirror_sk(const int8_t* xs, int ks, const uint32_t* wt,
                                                      const CompactWin<K2>& win, typename Op::Acc (&dot)[MT],
                                                      int active_mt, int lane) {
    const auto b0 = w4a8_moe_decode_mirror<K2>(wt, win);
    auto run_n = [&](int base) {
        auto a_cur = Op::load_a32(xs, 16 * base, ks, lane);
#pragma unroll
        for (int j = 0; j + 1 < STEP; ++j) {
            const auto a_nxt = Op::load_a32(xs, 16 * (base + j + 1), ks, lane);
            dot[base + j] = Op::mma(a_cur, b0, dot[base + j]);
            a_cur = a_nxt;
        }
        dot[base + STEP - 1] = Op::mma(a_cur, b0, dot[base + STEP - 1]);
    };
    run_n(0);
#pragma unroll
    for (int b = STEP; b < MT; b += STEP) {
        if (active_mt > b) run_n(b);
    }
}
#endif

// Zero-conflict XOR-swizzled epilogue row FWHT + compile-time specialized NT store (exact (v * kHadScale) * sv order).
template <int Y_KIND>
__device__ __forceinline__ void w4a8_moe_had_store4_xor(const float* epi_row, int rloc, const float sv[4], void* y,
                                                        long long off, int lane) {
    const int col_lds = (4 * lane) ^ ((rloc & 1) << 4);
    const f32x4 u4 = *reinterpret_cast<const f32x4*>(epi_row + col_lds);
    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
    fwht128(v, lane);
    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
    if constexpr (Y_KIND == 2) {
        const uint32_t lo = static_cast<uint32_t>(bf16_bits(o4[0])) | (static_cast<uint32_t>(bf16_bits(o4[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(bf16_bits(o4[2])) | (static_cast<uint32_t>(bf16_bits(o4[3])) << 16);
        __builtin_nontemporal_store(u32x2{lo, hi}, reinterpret_cast<u32x2*>(static_cast<uint16_t*>(y) + off));
    } else if constexpr (Y_KIND == 1) {
        const h4 o = {
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[0], -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[1], -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[2], -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[3], -65504.f), 65504.f))),
        };
        __builtin_nontemporal_store(__builtin_bit_cast(u32x2, o),
                                    reinterpret_cast<u32x2*>(static_cast<uint16_t*>(y) + off));
    } else {
        store4_out(y, 0, off, o4);
    }
}

// Double-buffered 0-conflict XOR epilogue with vectorized f32x4 LDS sc/sm loads (eliminates 128 serial ds_load waits).
template <int Y_KIND, bool IS_DOWN, typename EpiMem>
__device__ __forceinline__ void w4a8_moe_epi_emit(const i32x8 (&dot)[kW8MoeMT], EpiMem& e, const float (&sv0)[4],
                                                  void* y, int y_stride, int first, int cnt, int col, int col0,
                                                  int wave, int lane) {
    const int h = lane >> 4;
#pragma clang loop unroll(full)
    for (int i = 0; i < kW8MoeMT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
        const int rbase = 16 * i + 8 * h;
        const f32x4 sc0 = *reinterpret_cast<const f32x4*>(e.sc + rbase);
        const f32x4 sc1 = *reinterpret_cast<const f32x4*>(e.sc + rbase + 4);
        const f32x4 sm0 = *reinterpret_cast<const f32x4*>(e.sm + rbase);
        const f32x4 sm1 = *reinterpret_cast<const f32x4*>(e.sm + rbase + 4);
        const float scv[8] = {sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3]};
        const float smv[8] = {sm0[0], sm0[1], sm0[2], sm0[3], sm1[0], sm1[1], sm1[2], sm1[3]};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = 8 * h + r;
            e.epi[eb][rloc][col ^ ((rloc & 1) << 4)] = __builtin_fmaf(scv[r], static_cast<float>(dot[i][r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const long long dst_r = IS_DOWN ? static_cast<long long>(e.mem[row])
                                                : static_cast<long long>(first + row);
                w4a8_moe_had_store4_xor<Y_KIND>(e.epi[eb][rloc], rloc, sv0, y, dst_r * y_stride + col0, lane);
            }
        }
    }
}

#if TF_DEVICE_WMMA_GFX12
// Shared wrapped-mirror BK=32 ping-pong K-loop for K2 in {8, 10} (<=189 VGPRs, 2 WGs/CU, 0 spills).
template <class Op, int K2, bool USE_NT, typename KMem>
__device__ __forceinline__ void w4a8_moe_mirror_kloop(KMem& km, const int8_t* xq, const uint32_t* t_blk,
                                                      long long stride_k, int first, int cnt, int K,
                                                      typename Op::Acc (&dot)[kW8MoeMT], int tid, int wave, int lane) {
    constexpr int TW = 4 * K2;
    constexpr int PAD = w4a8_moe_pad<K2>();
    constexpr int WSTRIDE = TW + PAD;
    constexpr int kW16Words = 8 * WSTRIDE;
    constexpr int kWVecsPerWave = TW / 4;
    constexpr int kWVecsPerKs = 8 * kWVecsPerWave;
    constexpr int kW32Vec4 = 2 * kWVecsPerKs;
    constexpr int kPadVecs = PAD / 4;

    const int xc = tid & 1, xr = tid >> 1, r0_s = min(xr, cnt - 1), r1_s = min(xr + 128, cnt - 1), n_k32 = K >> 5;
    const bool w_ok = (kW32Vec4 == 256) || (tid < kW32Vec4);
    const int w_idx = w_ok ? tid : 0;
    const int wk_t = w_idx / kWVecsPerKs;
    const int in_ks = w_idx - wk_t * kWVecsPerKs;
    const int w_wave = in_ks / kWVecsPerWave;
    const int w_q = in_ks - w_wave * kWVecsPerWave;
    const int w_lds_off = (wk_t * 8 + w_wave) * WSTRIDE + w_q * 4;
    const bool w_pad_ok = w_ok && (w_q < kPadVecs);
    const int w_rel = wk_t * static_cast<int>(stride_k) + in_ks * 4;

    const int8_t* xb = uniform_ptr(xq + static_cast<long long>(first) * K);
    const int x0_rel = r0_s * K + xc * 16, x1_rel = r1_s * K + xc * 16;

    u32x4 rx0, rx1, rw;
    auto fetch_step = [&](int k32) {
        rx0 = *gl(reinterpret_cast<const u32x4*>(xb + x0_rel + k32 * 32));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xb + x1_rel + k32 * 32));
        if (w_ok) {
            const u32x4* vp = reinterpret_cast<const u32x4*>(t_blk + static_cast<long long>(k32) * (2 * stride_k) + w_rel);
            rw = USE_NT ? __builtin_nontemporal_load(gl(vp)) : *gl(vp);
        }
    };
    auto stash_step = [&](int buf) {
        store_x32_swiz(km.xs[buf], xr, xc, rx0);
        store_x32_swiz(km.xs[buf], xr + 128, xc, rx1);
        if (w_ok) {
            *reinterpret_cast<u32x4*>(km.ws[buf] + w_lds_off) = rw;
            if constexpr (PAD > 0) {
                if (w_pad_ok) *reinterpret_cast<u32x4*>(km.ws[buf] + w_lds_off + TW) = rw;
            }
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    const int active_mt = uniform_i32((cnt + 15) >> 4);
#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) dot[i] = typename Op::Acc{};
    stash_step(0);
    lds_barrier();

    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_mirror_sk<Op, K2, kW8MoeMT, 2>(km.xs[0], 0, km.ws[0] + wave * WSTRIDE, win, dot, active_mt, lane);
        w4a8_step32_mirror_sk<Op, K2, kW8MoeMT, 2>(km.xs[0], 1, km.ws[0] + kW16Words + wave * WSTRIDE, win, dot, active_mt, lane);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        w4a8_step32_mirror_sk<Op, K2, kW8MoeMT, 2>(km.xs[1], 0, km.ws[1] + wave * WSTRIDE, win, dot, active_mt, lane);
        w4a8_step32_mirror_sk<Op, K2, kW8MoeMT, 2>(km.xs[1], 1, km.ws[1] + kW16Words + wave * WSTRIDE, win, dot, active_mt, lane);
        if (k32 + 2 < n_k32) { stash_step(0); lds_barrier(); }
    }
    lds_barrier();
}
#endif

// Wrapped-mirror 256x128 MoE core for K2 in {8, 10}: <=189 VGPRs (2 WGs/CU on k8/k10), 0 spills, 0-conflict XOR epi.
template <class Op, int K2, bool USE_NT, bool IS_DOWN, int Y_KIND_CT>
__device__ __forceinline__ void w4a8_moe_mirror_core(const int8_t* xq, const float* x_scale, const float* x_sum,
                                                     const uint32_t* t_blk, long long stride_k, const __half* svh_row,
                                                     const int* members, void* y, int y_kind_rt, int y_stride,
                                                     int first, int cnt, int K, int nb) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int kW32Words = 16 * (4 * K2 + w4a8_moe_pad<K2>());
    union StageMem {
        struct { int8_t xs[2][kW8MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; float sc[kW8MoeBM]; float sm[kW8MoeBM]; int mem[IS_DOWN ? kW8MoeBM : 1]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x), wave = uniform_i32(tid >> 5), lane = tid & 31;
    typename Op::Acc dot[kW8MoeMT];
    w4a8_moe_mirror_kloop<Op, K2, USE_NT>(sm.k, xq, t_blk, stride_k, first, cnt, K, dot, tid, wave, lane);

    const bool rok = tid < cnt;
    sm.e.sc[tid] = rok ? (kW8Scale * x_scale[first + tid]) : 0.f;
    sm.e.sm[tid] = rok ? (kW8Bias * x_sum[first + tid]) : 0.f;
    if constexpr (IS_DOWN) sm.e.mem[tid] = rok ? members[first + tid] : 0;
    lds_barrier();

    const int col = wave * 16 + (lane & 15), col0 = nb * 128 + 4 * lane;
    float sv0[4];
    load4_f16(svh_row, col0, sv0);
    if constexpr (Y_KIND_CT >= 0) {
        w4a8_moe_epi_emit<Y_KIND_CT, IS_DOWN>(dot, sm.e, sv0, y, y_stride, first, cnt, col, col0, wave, lane);
    } else if (uniform_i32(y_kind_rt) == 2) {
        w4a8_moe_epi_emit<2, IS_DOWN>(dot, sm.e, sv0, y, y_stride, first, cnt, col, col0, wave, lane);
    } else {
        w4a8_moe_epi_emit<0, IS_DOWN>(dot, sm.e, sv0, y, y_stride, first, cnt, col, col0, wave, lane);
    }
#else
    (void)xq, (void)x_scale, (void)x_sum, (void)t_blk, (void)stride_k, (void)svh_row;
    (void)members, (void)y, (void)y_kind_rt, (void)y_stride, (void)first, (void)cnt, (void)K, (void)nb;
    __builtin_trap();
#endif
}

// Private 8-wave 2-pass fallback for K > 2048 (kept separate from rot_quant_row_8w to preserve rot_in_group VGPRs).
__device__ __forceinline__ void w4a8_moe_rot_row_8w_2p(const void* x, int x_kind, long long src, const __half* suh,
                                                       long long e_off, int8_t* xq, long long dst, float* x_scale,
                                                       float* x_sum, long long row_idx, int K, int wave, int lane,
                                                       float (&s_max)[8], int (&s_sum)[8]) {
    const int n_kb = K >> 7;
    float wm = 0.f;
    for (int kb = wave; kb < n_kb; kb += 8) {
        const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
        float xv[4], sv[4];
        load4(x, x_kind, src + col, xv);
        load4_f16(suh, e_off + col, sv);
        float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) wm = fmaxf(wm, fabsf(v[j] * kHadScale));
    }
    wm = wave_max_f32(wm);
    if (lane == 0) s_max[wave] = wm;
    lds_barrier();
    float am = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) am = fmaxf(am, s_max[w]);
    const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
    const float inv = am > 0.f ? (127.f / am) : 0.f;
    int qs = 0;
    for (int kb = wave; kb < n_kb; kb += 8) {
        const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
        float xv[4], sv[4];
        load4(x, x_kind, src + col, xv);
        load4_f16(suh, e_off + col, sv);
        float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
        fwht128(v, lane);
        float s[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
        *reinterpret_cast<uint32_t*>(xq + dst + col) = quant4_i8(s, inv, qs);
    }
    qs = wave_sum_i32(qs);
    if (lane == 0) s_sum[wave] = qs;
    lds_barrier();
    if (wave == 0 && lane == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        x_scale[row_idx] = sc;
        x_sum[row_idx] = sc * static_cast<float>(tot);
    }
    lds_barrier();
}

// Coalesced 256-thr (4 rows x 2 waves) expert-ordered MoE rot_in: LDS suh cache, NT stores, deadlock-free for any cnt.
__device__ __forceinline__ void w4a8_moe_rot_in_r2_body(const Exl3W4A8MoeRotInArgs& a) {
    __shared__ __attribute__((aligned(16))) __half s_suh[2][2048];
    __shared__ float s_max[2][8];
    __shared__ int s_sum[2][8];
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = uniform_i32(a.items[3 * item + 2]);
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int n_kb = a.K >> 7;
    const long long e_off = static_cast<long long>(e) * a.K;
    const bool has_u = (a.xu_q != nullptr);

    if (a.K == 2048 && a.x_kind == 2) {
        for (int idx = tid; idx < 256; idx += 256) {
            *reinterpret_cast<u32x4*>(s_suh[0] + idx * 8) = *gl(reinterpret_cast<const u32x4*>(a.suh_g + e_off) + idx);
            if (has_u) *reinterpret_cast<u32x4*>(s_suh[1] + idx * 8) = *gl(reinterpret_cast<const u32x4*>(a.suh_u + e_off) + idx);
        }
        lds_barrier();

        const int r_step = static_cast<int>(gridDim.x) * 8;
        for (int r = static_cast<int>(blockIdx.x) * 8 + wave; r < cnt; r += r_step) {
            const int p_idx = a.members[first + r];
            const int tok = a.x_div > 1 ? (p_idx / a.x_div) : p_idx;
            const uint16_t* xb = static_cast<const uint16_t*>(a.x) + static_cast<long long>(tok) * 2048;
            const long long dst = static_cast<long long>(first + r) * 2048;
            u32x2 rx[16];
#pragma unroll
            for (int kb = 0; kb < 16; ++kb) rx[kb] = *gl(reinterpret_cast<const u32x2*>(xb + kb * 128 + 4 * lane));
            auto emit_1w = [&](const __half* suh_lds, int8_t* xq, float* xsc, float* xsm) {
                float reg[16][4], mg = 0.f;
#pragma unroll
                for (int kb = 0; kb < 16; ++kb) {
                    const int col = kb * 128 + 4 * lane;
                    float sv[4];
                    load4_lds_f16(suh_lds, col, sv);
                    float v[4] = {
                        __uint_as_float((rx[kb][0] & 0xffffu) << 16) * sv[0],
                        __uint_as_float(rx[kb][0] & 0xffff0000u) * sv[1],
                        __uint_as_float((rx[kb][1] & 0xffffu) << 16) * sv[2],
                        __uint_as_float(rx[kb][1] & 0xffff0000u) * sv[3],
                    };
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        reg[kb][j] = v[j] * kHadScale;
                        mg = fmaxf(mg, fabsf(reg[kb][j]));
                    }
                }
                const float am = wave_max_f32(mg);
                const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
                const float inv = am > 0.f ? (127.f / am) : 0.f;
                int qs = 0;
#pragma unroll
                for (int kb = 0; kb < 16; ++kb) {
                    const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
                    __builtin_nontemporal_store(quant4_i8(reg[kb], inv, qs),
                                                reinterpret_cast<uint32_t*>(xq + dst + col));
                }
                if (xsm != nullptr) {
                    qs = wave_sum_i32(qs);
                    if (lane == 0) { xsc[first + r] = sc; xsm[first + r] = sc * static_cast<float>(qs); }
                } else if (lane == 0) {
                    xsc[first + r] = sc;
                }
            };
            emit_1w(s_suh[0], a.xg_q, a.xg_scale, a.xg_sum);
            if (has_u) emit_1w(s_suh[1], a.xu_q, a.xu_scale, a.xu_sum);
        }
    } else if (n_kb <= 16) {
        const int pair_id = wave >> 1, sub_w = wave & 1;
        const int n_v4 = a.K >> 3;
        for (int idx = tid; idx < n_v4; idx += 256) {
            *reinterpret_cast<u32x4*>(s_suh[0] + idx * 8) = *gl(reinterpret_cast<const u32x4*>(a.suh_g + e_off) + idx);
            if (has_u) *reinterpret_cast<u32x4*>(s_suh[1] + idx * 8) = *gl(reinterpret_cast<const u32x4*>(a.suh_u + e_off) + idx);
        }
        lds_barrier();

        const int r_step = static_cast<int>(gridDim.x) * 4;
        for (int r0 = static_cast<int>(blockIdx.x) * 4; r0 < cnt; r0 += r_step) {
            const int r = r0 + pair_id;
            const bool active = r < cnt;
            u32x2 rx[8];
            long long src = 0, dst = 0;
            if (active) {
                const int p_idx = a.members[first + r], tok = a.x_div > 1 ? (p_idx / a.x_div) : p_idx;
                src = static_cast<long long>(tok) * a.K;
                dst = static_cast<long long>(first + r) * a.K;
                if (a.x_kind != 0) {
                    const uint16_t* xb = static_cast<const uint16_t*>(a.x) + src;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int kb = sub_w + 2 * p;
                        if (kb < n_kb) rx[p] = *gl(reinterpret_cast<const u32x2*>(xb + kb * 128 + 4 * lane));
                    }
                }
            }
            auto emit_one = [&](const __half* suh_lds, int8_t* xq, float* xsc, float* xsm, int sb) {
                float reg[8][4], mg = 0.f;
                if (active) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int kb = sub_w + 2 * p;
                        if (kb < n_kb) {
                            const int col = kb * 128 + 4 * lane;
                            float xv[4], sv[4];
                            if (a.x_kind == 2) {
                                xv[0] = __uint_as_float((rx[p][0] & 0xffffu) << 16);
                                xv[1] = __uint_as_float(rx[p][0] & 0xffff0000u);
                                xv[2] = __uint_as_float((rx[p][1] & 0xffffu) << 16);
                                xv[3] = __uint_as_float(rx[p][1] & 0xffff0000u);
                            } else if (a.x_kind == 1) {
                                const h4 h = __builtin_bit_cast(h4, rx[p]);
                                xv[0] = static_cast<float>(h[0]); xv[1] = static_cast<float>(h[1]);
                                xv[2] = static_cast<float>(h[2]); xv[3] = static_cast<float>(h[3]);
                            } else {
                                load4(a.x, 0, src + col, xv);
                            }
                            load4_lds_f16(suh_lds, col, sv);
                            float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
                            fwht128(v, lane);
#pragma unroll
                            for (int j = 0; j < 4; ++j) { reg[p][j] = v[j] * kHadScale; mg = fmaxf(mg, fabsf(reg[p][j])); }
                        }
                    }
                }
                mg = wave_max_f32(mg);
                if (lane == 0) s_max[sb][wave] = mg;
                lds_barrier();
                int qs = 0;
                float sc = 0.f;
                if (active) {
                    const float am = fmaxf(s_max[sb][2 * pair_id], s_max[sb][2 * pair_id + 1]);
                    sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
                    const float inv = am > 0.f ? (127.f / am) : 0.f;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int kb = sub_w + 2 * p;
                        if (kb < n_kb) {
                            const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
                            __builtin_nontemporal_store(quant4_i8(reg[p], inv, qs),
                                                        reinterpret_cast<uint32_t*>(xq + dst + col));
                        }
                    }
                }
                qs = wave_sum_i32(qs);
                if (lane == 0) s_sum[sb][wave] = qs;
                lds_barrier();
                if (active && sub_w == 0 && lane == 0) {
                    xsc[first + r] = sc;
                    xsm[first + r] = sc * static_cast<float>(s_sum[sb][2 * pair_id] + s_sum[sb][2 * pair_id + 1]);
                }
            };
            emit_one(s_suh[0], a.xg_q, a.xg_scale, a.xg_sum, 0);
            if (has_u) emit_one(s_suh[1], a.xu_q, a.xu_scale, a.xu_sum, 1);
            if (r0 + r_step < cnt) lds_barrier();
        }
    } else {
        for (int r = static_cast<int>(blockIdx.x); r < cnt; r += static_cast<int>(gridDim.x)) {
            const int pair = a.members[first + r], tok = a.x_div > 1 ? (pair / a.x_div) : pair;
            const long long src = static_cast<long long>(tok) * a.K, dst = static_cast<long long>(first + r) * a.K;
            w4a8_moe_rot_row_8w_2p(a.x, a.x_kind, src, a.suh_g, e_off, a.xg_q, dst, a.xg_scale, a.xg_sum, first + r,
                                   a.K, wave, lane, s_max[0], s_sum[0]);
            if (has_u)
                w4a8_moe_rot_row_8w_2p(a.x, a.x_kind, src, a.suh_u, e_off, a.xu_q, dst, a.xu_scale, a.xu_sum, first + r,
                                       a.K, wave, lane, s_max[1], s_sum[1]);
        }
    }
}

}  // namespace exl3
}  // namespace tf
