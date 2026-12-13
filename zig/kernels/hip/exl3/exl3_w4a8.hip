// EXL3 W4A8 INT8 WMMA prefill & grouped MoE kernels on gfx1201 (dense 256x128 TM=16; MoE 128x256/128x128x2 TM=8 TN=2).

#include "exl3/exl3_w4a8_common.hpp"
#include "exl3/exl3_w4a8_down_fused.hpp"
#include "exl3/exl3_w4a8_moe_fast.hpp"
#include "exl3/exl3_w4a8_moe_acc.hpp"

namespace {

using namespace tf::exl3;

template <class Op, int K2>
__device__ __forceinline__ void dense_w4a8_tile(const Exl3W4A8DenseMat& mat, int block_row0, int rows_end, int nb, int K) {
    const int cnt = min(kW8BM, rows_end - block_row0);
    if (cnt <= 0) return;
    const uint32_t* t_base = mat.T + nb * mat.stride_nb;
    w4a8_256x128_core<Op, K2>(mat.xq, mat.x_scale, mat.x_sum, t_base, mat.stride_k, block_row0, cnt, K,
        [&](const typename Op::Acc (&dot)[kW8MT], float (&epi)[2][kW8EpiRows][kW8LDE], const float (&sc)[kW8BM],
            const float (&smv)[kW8BM], int wave, int lane) {
            const int h = lane >> 4, col = wave * 16 + (lane & 15), col_base = nb * 128 + 4 * lane;
            float sv[4];
            load4_f16(mat.svh, col_base, sv);
#pragma unroll
            for (int i = 0; i < kW8MT; ++i) {
                if (16 * i >= cnt) break;
                const int eb = i & 1;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = 16 * i + 8 * h + r;
                    epi[eb][8 * h + r][col] = __builtin_fmaf(sc[rr], static_cast<float>(dot[i][r]), smv[rr]);
                }
                lds_barrier();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int rloc = wave + 8 * p, row = 16 * i + rloc;
                    if (row < cnt)
                        w4a8_had_store4(epi[eb][rloc], sv, mat.y, mat.y_kind,
                                        static_cast<long long>(block_row0 + row) * mat.N + col_base, lane);
                }
            }
        });
}

// Shared 8-wave 256x128 MoE W4A8 core (2 WGs/CU, TM=16, TN=1, SK2, double-buffered 0-conflict XOR epilogue).
template <class Op, int K2, bool USE_NT, bool IS_DOWN, int Y_KIND_CT>
__device__ __forceinline__ void w4a8_moe_256x128_core(const int8_t* xq, const float* x_scale, const float* x_sum,
                                                      const uint32_t* t_blk, long long stride_k, const __half* svh_row,
                                                      const int* members, void* y, int y_kind_rt, int y_stride,
                                                      int first, int cnt, int K, int nb) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kW32Words = 2 * kW16Words;
    constexpr bool kWVec2 = (K2 <= 8);
    constexpr int kWVecWords = kWVec2 ? 2 : 4;
    constexpr int kWSlabVecs = kW16Words / kWVecWords;
    constexpr int kWAllVecs = kW32Words / kWVecWords;

    union StageMem {
        struct { int8_t xs[2][kW8MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; float sc[kW8MoeBM]; float sm[kW8MoeBM]; int mem[IS_DOWN ? kW8MoeBM : 1]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int xc = tid & 1, xr = tid >> 1, r0_s = min(xr, cnt - 1), r1_s = min(xr + 128, cnt - 1), n_k32 = K >> 5;
    const int w_idx = (kWAllVecs == 256) ? tid : min(tid, kWAllVecs - 1);
    const int wk_t = w_idx / kWSlabVecs, wo_t = (w_idx - wk_t * kWSlabVecs) * kWVecWords;
    const int8_t* xb = uniform_ptr(xq + static_cast<long long>(first) * K);
    const int x0_rel = r0_s * K + xc * 16, x1_rel = r1_s * K + xc * 16;
    const int w_rel = wk_t * static_cast<int>(stride_k) + wo_t;

    u32x4 rx0, rx1;
    u32x2 rw2;
    u32x4 rw4;
    auto fetch_step = [&](int k32) {
        rx0 = *gl(reinterpret_cast<const u32x4*>(xb + x0_rel + k32 * 32));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xb + x1_rel + k32 * 32));
        const uint32_t* wp = t_blk + static_cast<long long>(k32) * (2 * stride_k) + w_rel;
        if constexpr (kWVec2) {
            const u32x2* vp = reinterpret_cast<const u32x2*>(wp);
            rw2 = USE_NT ? __builtin_nontemporal_load(gl(vp)) : *gl(vp);
        } else {
            const u32x4* vp = reinterpret_cast<const u32x4*>(wp);
            rw4 = USE_NT ? __builtin_nontemporal_load(gl(vp)) : *gl(vp);
        }
    };
    auto stash_step = [&](int buf) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        store_x32_swiz(sm.k.xs[buf], xr, xc, rx0);
        store_x32_swiz(sm.k.xs[buf], xr + 128, xc, rx1);
        if constexpr (kWAllVecs == 256) {
            if constexpr (kWVec2) *reinterpret_cast<u32x2*>(sm.k.ws[buf] + tid * 2) = rw2;
            else *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw4;
        } else if (tid < kWAllVecs) {
            if constexpr (kWVec2) *reinterpret_cast<u32x2*>(sm.k.ws[buf] + tid * 2) = rw2;
            else *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw4;
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    const int active_mt = uniform_i32((cnt + 15) >> 4);
    typename Op::Acc dot[kW8MoeMT];
#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) dot[i] = typename Op::Acc{};
    stash_step(0);
    lds_barrier();

    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_tn1_sk<Op, K2, kW8MoeMT, 2>(sm.k.xs[0], 0, sm.k.ws[0] + wave * TW, win, dot, active_mt, lane);
        w4a8_step32_tn1_sk<Op, K2, kW8MoeMT, 2>(sm.k.xs[0], 1, sm.k.ws[0] + kW16Words + wave * TW, win, dot, active_mt, lane);
        stash_step(1);
        lds_barrier();

        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        w4a8_step32_tn1_sk<Op, K2, kW8MoeMT, 2>(sm.k.xs[1], 0, sm.k.ws[1] + wave * TW, win, dot, active_mt, lane);
        w4a8_step32_tn1_sk<Op, K2, kW8MoeMT, 2>(sm.k.xs[1], 1, sm.k.ws[1] + kW16Words + wave * TW, win, dot, active_mt, lane);
        if (k32 + 2 < n_k32) { stash_step(0); lds_barrier(); }
    }
    lds_barrier();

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

// Grouped MoE Down W4A8 (256x128, 8 waves, 2 WGs/CU on k8/k10/k16, wrapped-mirror for k8/k10, 0-conflict XOR epi).
template <class Op, int K2>
__device__ __forceinline__ void moe_down_w4a8_body(const Exl3W4A8MoeDownArgs& a) {
    const int nb = blockIdx.x, item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;
    const uint32_t* td = uniform_ptr((a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                : a.td_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    if constexpr (K2 == 8 || K2 == 10) {
        w4a8_moe_mirror_core<Op, K2, true, true, -1>(a.xd_q, a.xd_scale, a.xd_sum, td, a.stride_k,
            a.svh_d + static_cast<long long>(e) * a.D, a.members, a.y, a.y_kind, a.D, first, cnt, a.K, nb);
    } else {
        w4a8_moe_256x128_core<Op, K2, true, true, -1>(a.xd_q, a.xd_scale, a.xd_sum, td, a.stride_k,
            a.svh_d + static_cast<long long>(e) * a.D, a.members, a.y, a.y_kind, a.D, first, cnt, a.K, nb);
    }
}

// Split Grouped MoE Gate+Up W4A8 (256x128, 8 waves, 2 WGs/CU on k8/k16, wrapped-mirror for k8, 0-conflict XOR epi).
template <class Op, int K2>
__device__ __forceinline__ void moe_gateup_split_w4a8_body(const Exl3W4A8MoeGateUpSplitArgs& a) {
    const int nb_tot = a.N >> 7, bx = static_cast<int>(blockIdx.x);
    const int mat = bx >= nb_tot ? 1 : 0, nb = bx - mat * nb_tot;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;
    const bool use_u = (mat != 0) && (a.xu_q != nullptr);
    const uint64_t* tptrs = mat ? a.tu_ptrs : a.tg_ptrs;
    const uint32_t* tbase = mat ? a.tu_base : a.tg_base;
    const uint32_t* tw = uniform_ptr((tptrs ? reinterpret_cast<const uint32_t*>(tptrs[e])
                                            : tbase + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    void* yout = mat ? a.u_out : a.g_out;
    if constexpr (K2 == 8) {
        w4a8_moe_mirror_core<Op, K2, true, false, 1>(use_u ? a.xu_q : a.xg_q, use_u ? a.xu_scale : a.xg_scale,
            use_u ? a.xu_sum : a.xg_sum, tw, a.stride_k, (mat ? a.svh_u : a.svh_g) + static_cast<long long>(e) * a.N,
            nullptr, yout, 1, a.N, first, cnt, a.K, nb);
    } else {
        w4a8_moe_256x128_core<Op, K2, true, false, 1>(use_u ? a.xu_q : a.xg_q, use_u ? a.xu_scale : a.xg_scale,
            use_u ? a.xu_sum : a.xg_sum, tw, a.stride_k, (mat ? a.svh_u : a.svh_g) + static_cast<long long>(e) * a.N,
            nullptr, yout, 1, a.N, first, cnt, a.K, nb);
    }
}

// Grouped MoE Gate+Up W4A8 (256x128x2, 16 waves = 512 thr, TM=16, TN=1, BK=32, 40 KiB LDS, <=192 VGPRs).
template <class Op, int K2>
__device__ __forceinline__ void moe_gateup_w4a8_body(const Exl3W4A8MoeGateUpArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kWMatWords = 2 * kW16Words;
    constexpr int kWAllWords = 2 * kWMatWords;
    constexpr bool kWVec2 = (K2 <= 8);
    constexpr int kWVecWords = kWVec2 ? 2 : 4;
    constexpr int kWSlabVecs = kW16Words / kWVecWords;
    constexpr int kWAllVecs = kWAllWords / kWVecWords;

    const int nb = blockIdx.x;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        struct { int8_t xs[2][2][kW8MoeBM * 32]; uint32_t ws[2][kWAllWords]; } k;
        struct { float epi[2][kW8EpiRows][kW8LDE]; float sc[2][kW8MoeBM]; float sm[2][kW8MoeBM]; float sv[3][128]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x, wave = uniform_i32(tid >> 5), lane = tid & 31;
    const int mat = wave >> 3, wn = wave & 7;
    const bool shared_x = (a.xu_q == nullptr);
    const int xmat = shared_x ? 0 : mat;
    const uint32_t* tg = uniform_ptr((a.tg_ptrs ? reinterpret_cast<const uint32_t*>(a.tg_ptrs[e])
                                                : a.tg_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const uint32_t* tu = uniform_ptr((a.tu_ptrs ? reinterpret_cast<const uint32_t*>(a.tu_ptrs[e])
                                                : a.tu_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const int xc = tid & 1, xr = tid >> 1, xr_s = min(xr, cnt - 1), n_k32 = a.K >> 5;
    const int w_idx = (kWAllVecs == 512) ? tid : min(tid, kWAllVecs - 1);
    const int slot = w_idx / kWSlabVecs, wm_t = slot >> 1, wk_t = slot & 1;
    const int wo_t = (w_idx - slot * kWSlabVecs) * kWVecWords;
    const int8_t* xg_base = uniform_ptr(a.xg_q + static_cast<long long>(first) * a.K);
    const int8_t* xu_base = shared_x ? xg_base : uniform_ptr(a.xu_q + static_cast<long long>(first) * a.K);
    const int x_rel = xr_s * a.K + xc * 16;
    const int w_rel = wk_t * static_cast<int>(a.stride_k) + wo_t;
    const uint32_t* w_base = (kWAllVecs == 512) ? uniform_ptr(wm_t ? tu : tg) : nullptr;

    u32x4 rxg, rxu;
    u32x2 rw2;
    u32x4 rw4;
    auto fetch_step = [&](int k32) {
        const int xoff = x_rel + k32 * 32;
        rxg = *gl(reinterpret_cast<const u32x4*>(xg_base + xoff));
        if (!shared_x) rxu = *gl(reinterpret_cast<const u32x4*>(xu_base + xoff));
        const uint32_t* wb = (kWAllVecs == 512) ? w_base : (wm_t ? tu : tg);
        const uint32_t* wp = wb + static_cast<long long>(k32) * (2 * a.stride_k) + w_rel;
        if constexpr (kWVec2) rw2 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(wp)));
        else rw4 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(wp)));
    };
    auto stash_step = [&](int buf) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        store_x32_swiz(sm.k.xs[buf][0], xr, xc, rxg);
        if (!shared_x) store_x32_swiz(sm.k.xs[buf][1], xr, xc, rxu);
        if constexpr (kWAllVecs == 512) {
            if constexpr (kWVec2) *reinterpret_cast<u32x2*>(sm.k.ws[buf] + tid * 2) = rw2;
            else *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw4;
        } else if (tid < kWAllVecs) {
            if constexpr (kWVec2) *reinterpret_cast<u32x2*>(sm.k.ws[buf] + tid * 2) = rw2;
            else *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw4;
        }
    };

    fetch_step(0);
    const CompactWin<K2> win(lane);
    const int active_mt = uniform_i32((cnt + 15) >> 4);
    typename Op::Acc dot[kW8MoeMT];
#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) dot[i] = typename Op::Acc{};
    stash_step(0);
    lds_barrier();

    int buf = 0;
    for (int k32 = 0; k32 < n_k32; ++k32) {
        if (k32 + 1 < n_k32) fetch_step(k32 + 1);
        const uint32_t* wmat = sm.k.ws[buf] + mat * kWMatWords + wn * TW;
        w4a8_step32_tn1_sk<Op, K2, kW8MoeMT>(sm.k.xs[buf][xmat], 0, wmat, win, dot, active_mt, lane);
        w4a8_step32_tn1_sk<Op, K2, kW8MoeMT>(sm.k.xs[buf][xmat], 1, wmat + kW16Words, win, dot, active_mt, lane);
        if (k32 + 1 < n_k32) { buf ^= 1; stash_step(buf); lds_barrier(); }
    }
    lds_barrier();

    if (tid < kW8MoeBM) {
        const bool rok = tid < cnt;
        sm.e.sc[0][tid] = rok ? (kW8Scale * a.xg_scale[first + tid]) : 0.f;
        sm.e.sm[0][tid] = rok ? (kW8Bias * a.xg_sum[first + tid]) : 0.f;
    } else if (!shared_x) {
        const int r = tid - kW8MoeBM;
        const bool rok = r < cnt;
        sm.e.sc[1][r] = rok ? (kW8Scale * a.xu_scale[first + r]) : 0.f;
        sm.e.sm[1][r] = rok ? (kW8Bias * a.xu_sum[first + r]) : 0.f;
    }
    if (tid < 128) {
        const long long s_idx = static_cast<long long>(e) * a.N + nb * 128 + tid;
        sm.e.sv[0][tid] = __half2float(a.svh_g[s_idx]);
        sm.e.sv[1][tid] = __half2float(a.svh_u[s_idx]);
        sm.e.sv[2][tid] = __half2float(a.suh_d[s_idx]);
    }
    lds_barrier();

    const int h = lane >> 4, c = lane & 15, col = wn * 16 + c, col_base = nb * 128 + 4 * lane;

#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) {
        if (16 * i >= cnt) break;
        if (i > 0) lds_barrier();
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 16 * i + 8 * h + r;
            sm.e.epi[mat][8 * h + r][col] = __builtin_fmaf(sm.e.sc[xmat][rr], static_cast<float>(dot[i][r]), sm.e.sm[xmat][rr]);
        }
        lds_barrier();
        const int row = 16 * i + wave;
        if (row < cnt) {
            const f32x4 g4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[0][wave][4 * lane]);
            const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[1][wave][4 * lane]);
            const f32x4 sg = *reinterpret_cast<const f32x4*>(&sm.e.sv[0][4 * lane]);
            const f32x4 su = *reinterpret_cast<const f32x4*>(&sm.e.sv[1][4 * lane]);
            const f32x4 sd = *reinterpret_cast<const f32x4*>(&sm.e.sv[2][4 * lane]);
            float gv[4] = {g4[0], g4[1], g4[2], g4[3]}, uv[4] = {u4[0], u4[1], u4[2], u4[3]};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j] * kHadScale * sg[j], uv[j] * kHadScale * su[j], a.limit, a.act_mode) * sd[j];
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
            store4_out(a.xd, 2, static_cast<long long>(first + row) * a.N + col_base, o4);
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace

// Parallel deterministic 3-pass MoE route (128 WGs, bit-exact with tf_exl3_moe_route, ~8x faster at M=8K).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_route_hist(const int* __restrict__ pick, int pairs, int experts, int* __restrict__ seg_cnt) {
    extern __shared__ int cnt[];
    const int s = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < experts; e += 256) cnt[e] = 0;
    lds_barrier();
    const int span = (pairs + kW8RouteSegs - 1) / kW8RouteSegs;
    const int p0 = s * span, p1 = min(pairs, p0 + span);
    for (int p = p0 + t; p < p1; p += 256) {
        const int e = pick[p];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) atomicAdd(&cnt[e], 1);
    }
    lds_barrier();
    for (int e = t; e < experts; e += 256) seg_cnt[s * experts + e] = cnt[e];
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_route_scan(int* __restrict__ seg_cnt, int experts, int tile, int* __restrict__ items,
                        int* __restrict__ item_count, int max_items) {
    extern __shared__ int sh[];
    route_scan_body(seg_cnt, experts, tile, items, item_count, max_items, sh);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_route_scatter(const int* __restrict__ pick, int pairs, int experts, const int* __restrict__ seg_off,
                           int* __restrict__ members, int* __restrict__ inv_pos) {
    extern __shared__ int sh[];
    route_scatter_body(pick, pairs, experts, seg_off, members, inv_pos, sh);
}

// Token-outer 2-wave MoE rot_in (reads x[tok] once into registers across all top_k experts; K <= 2048, bf16).
extern "C" __global__ void __launch_bounds__(64)
tf_exl3_w4a8_moe_rot_in_tok(const Exl3W4A8MoeRotInTokArgs a) {
    moe_rot_in_tok_body(a);
}

// Rotates x against up to 4 suh vectors and emits per-row int8 quantized activations + (scale, sum).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_rot_in_group(const Exl3W4A8RotGroupArgs a) {
    __shared__ float s_max[2][8];
    __shared__ int s_sum[2][8];
    const int row = a.m0 + static_cast<int>(blockIdx.x);
    if (row >= a.M) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long off = static_cast<long long>(row) * a.K;
    if (a.count == 2 && a.K <= 4096) {
        rot_quant_pair_8w(a.x, a.x_kind, off, a.suh[0], a.suh[1], a.xq[0], a.xq[1], a.x_scale[0], a.x_sum[0],
                          a.x_scale[1], a.x_sum[1], row, a.K, wave, lane, s_max, s_sum);
        return;
    }
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        rot_quant_row_8w(a.x, a.x_kind, off, a.suh[m], 0, a.xq[m], off, a.x_scale[m], a.x_sum[m], row, a.K,
                         wave, lane, s_max[0], s_sum[0]);
    }
}

// Grouped MoE per-row input rotation & int8 quantization (256-thr R2 4 rows x 2 waves, LDS suh cache, NT stores).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_moe_rot_in(const Exl3W4A8MoeRotInArgs a) {
    w4a8_moe_rot_in_r2_body(a);
}

// Fast barrier-free wave-per-row bf16 -> per-row int8 quantization (for MoE xd_bf16[pairs, N] -> xd_q).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_quant_rows(const void* __restrict__ src, int src_kind, int8_t* __restrict__ dst_q,
                        float* __restrict__ dst_scale, float* __restrict__ dst_sum, int rows, int N) {
    quant_rows_body(src, src_kind, dst_q, dst_scale, dst_sum, rows, N);
}

// Barrier-free wave-per-row fused silu(gate)*up + suh + fwht128 + int8 quantize (shared expert down input).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_silu_rot_in(const void* __restrict__ gate, const void* __restrict__ up, int src_kind,
                         const __half* __restrict__ suh, int8_t* __restrict__ dst_q, float* __restrict__ dst_scale,
                         float* __restrict__ dst_sum, int rows, int N) {
    silu_rot_in_body(gate, up, src_kind, suh, dst_q, dst_scale, dst_sum, rows, N);
}

// Per-expert wave-per-row fused SwiGLU + LDS suh_d + fwht128 + per-row int8 quantize (routed MoE down input).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_w4a8_moe_silu_rot_in(const Exl3W4A8MoeSiluRotArgs a) {
    moe_silu_rot_in_body(a);
}

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_W8_LB256 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
#define TF_EXL3_W8_LB256_8 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define TF_EXL3_W8_LB512 __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
#define TF_EXL3_W8_LB512_6 __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(6)))
#else
#define TF_EXL3_W8_LB256 __launch_bounds__(256)
#define TF_EXL3_W8_LB256_8 __launch_bounds__(256)
#define TF_EXL3_W8_LB512 __launch_bounds__(512)
#define TF_EXL3_W8_LB512_6 __launch_bounds__(512)
#endif

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_W4A8_KERNELS(K2_, GULB_, GSLB_, MDLB_, DLB_)                                                           \
    extern "C" __global__ void GULB_ tf_exl3_w4a8_moe_gateup_k##K2_(const Exl3W4A8MoeGateUpArgs a) {                   \
        moe_gateup_w4a8_body<WmmaI8, K2_>(a);                                                                          \
    }                                                                                                                  \
    extern "C" __global__ void GSLB_ tf_exl3_w4a8_moe_gateup_split_k##K2_(const Exl3W4A8MoeGateUpSplitArgs a) {        \
        moe_gateup_split_w4a8_body<WmmaI8, K2_>(a);                                                                    \
    }                                                                                                                  \
    extern "C" __global__ void MDLB_ tf_exl3_w4a8_moe_down_k##K2_(const Exl3W4A8MoeDownArgs a) {                       \
        moe_down_w4a8_body<WmmaI8, K2_>(a);                                                                            \
    }                                                                                                                  \
    extern "C" __global__ void DLB_ tf_exl3_w4a8_dense_k##K2_(const Exl3W4A8DenseArgs a) {                             \
        int bx, by;                                                                                                    \
        w8_band_tile(bx, by);                                                                                          \
        const int nb = a.nb0 + bx;                                                                                     \
        if (nb * 128 >= a.mat.N) return;                                                                               \
        dense_w4a8_tile<WmmaI8, K2_>(a.mat, a.m0 + by * kW8BM, min(a.M, a.m0 + a.m_count), nb, a.K);                   \
    }                                                                                                                  \
    extern "C" __global__ void DLB_ tf_exl3_w4a8_dense_group_k##K2_(const Exl3W4A8DenseGroupArgs a) {                  \
        int bx, by;                                                                                                    \
        w8_band_tile(bx, by);                                                                                          \
        int nb = a.nb0 + bx;                                                                                           \
        int sel = -1;                                                                                                  \
        for (int m = 0; m < kW8MaxGroup; ++m) {                                                                        \
            if (m >= a.count) break;                                                                                   \
            const int blocks = a.mats[m].N >> 7;                                                                       \
            if (sel < 0 && nb < blocks) sel = m;                                                                       \
            else if (sel < 0) nb -= blocks;                                                                            \
        }                                                                                                              \
        if (sel < 0) return;                                                                                           \
        Exl3W4A8DenseMat chosen = a.mats[0];                                                                           \
        if (sel == 1) chosen = a.mats[1];                                                                              \
        else if (sel == 2) chosen = a.mats[2];                                                                         \
        else if (sel == 3) chosen = a.mats[3];                                                                         \
        dense_w4a8_tile<WmmaI8, K2_>(chosen, a.m0 + by * kW8BM, min(a.M, a.m0 + a.m_count), nb, a.K);                  \
    }
#else
#define TF_EXL3_W4A8_KERNELS(K2_, GULB_, GSLB_, MDLB_, DLB_)                                                           \
    extern "C" __global__ void GULB_ tf_exl3_w4a8_moe_gateup_k##K2_(const Exl3W4A8MoeGateUpArgs) { __builtin_trap(); } \
    extern "C" __global__ void GSLB_ tf_exl3_w4a8_moe_gateup_split_k##K2_(const Exl3W4A8MoeGateUpSplitArgs) {          \
        __builtin_trap();                                                                                              \
    }                                                                                                                  \
    extern "C" __global__ void MDLB_ tf_exl3_w4a8_moe_down_k##K2_(const Exl3W4A8MoeDownArgs) { __builtin_trap(); }     \
    extern "C" __global__ void DLB_ tf_exl3_w4a8_dense_k##K2_(const Exl3W4A8DenseArgs) { __builtin_trap(); }           \
    extern "C" __global__ void DLB_ tf_exl3_w4a8_dense_group_k##K2_(const Exl3W4A8DenseGroupArgs) { __builtin_trap(); }
#endif

TF_EXL3_W4A8_KERNELS(4, TF_EXL3_W8_LB512_6, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256)
TF_EXL3_W4A8_KERNELS(6, TF_EXL3_W8_LB512_6, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256)
TF_EXL3_W4A8_KERNELS(8, TF_EXL3_W8_LB512, TF_EXL3_W8_LB256_8, TF_EXL3_W8_LB256_8, TF_EXL3_W8_LB256_8)
TF_EXL3_W4A8_KERNELS(10, TF_EXL3_W8_LB512_6, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256_8, TF_EXL3_W8_LB256)
TF_EXL3_W4A8_KERNELS(12, TF_EXL3_W8_LB512_6, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256, TF_EXL3_W8_LB256_8)
TF_EXL3_W4A8_KERNELS(16, TF_EXL3_W8_LB512_6, TF_EXL3_W8_LB256_8, TF_EXL3_W8_LB256_8, TF_EXL3_W8_LB256_8)
#undef TF_EXL3_W4A8_KERNELS

// Deterministic int32 fixed-point atomic MoE Down (k8/k10, 2 WGs/CU) + slim L3-pinned HC combine.
extern "C" __global__ void TF_EXL3_W8_LB256_8
tf_exl3_w4a8_moe_down_acc_k8(const Exl3W4A8MoeDownAccArgs a) {
#if TF_DEVICE_WMMA_GFX12
    w4a8_moe_down_acc_body<WmmaI8, 8>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
extern "C" __global__ void TF_EXL3_W8_LB256_8
tf_exl3_w4a8_moe_down_acc_k10(const Exl3W4A8MoeDownAccArgs a) {
#if TF_DEVICE_WMMA_GFX12
    w4a8_moe_down_acc_body<WmmaI8, 10>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_w4a8_moe_combine_hc_i32(const Exl3W4A8MoeCombineI32Args a) {
    w4a8_moe_combine_hc_i32_body(a);
}
