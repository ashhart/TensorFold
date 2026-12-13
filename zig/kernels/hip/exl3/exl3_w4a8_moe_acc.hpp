#pragma once

// Deterministic split int32-fast / int64-overflow atomic-accumulating MoE Down + L3-pinned slim HC combine for gfx1201.

#include "exl3/exl3_w4a8_moe_fast.hpp"

namespace tf {
namespace exl3 {

constexpr float kW8AccScale = 65536.0f;
constexpr float kW8AccInv = 1.0f / 65536.0f;
constexpr float kW8AccClamp = 1.0e17f;      // 8 * 1e17 < INT64_MAX (overflow-proof, covers |x| <= 1.5e12)
constexpr float kW8FastLim8 = 268435440.0f; // exact f32 < 2^28: 8 * 268435440 = 2,147,483,520 < INT32_MAX
constexpr uint32_t kW8OvfCap = 262144u;     // unzeroed sparse int64 overflow log capacity (4 MiB)

struct alignas(16) W8OvfEntry {
    long long val;
    uint32_t off;
    uint32_t pad;
};

struct Exl3W4A8MoeDownAccArgs {
    const int8_t* xd_q;
    const float* xd_scale;
    const float* xd_sum;
    const uint32_t* td_base;
    const uint64_t* td_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const int* members;
    const float* wts;
    const __half* svh_d;
    int* acc;
    W8OvfEntry* ovf_log;
    uint8_t* ovf_row;
    unsigned int* ovf_count;
    int K;
    int D;
    int M;
    int top_k;
    int wts_stride;
    int nb0;
    int nb_slice;
    int item_start;
    int slice_idx;
};

struct Exl3W4A8MoeCombineI32Args {
    int* acc;
    const W8OvfEntry* ovf_log;
    uint8_t* ovf_row;
    const unsigned int* ovf_count;
    const float* wts;
    const void* shared;
    void* h;
    const void* inject;
    float* part_sq;
    int shared_kind;
    int kind;
    int M;
    int top_k;
    int wts_stride;
    int D;
    int streams;
    int nb0;
    int nb_slice;
    int m0;
    int h_row_stride;
    int h_stream_stride;
    int slice_idx;
};

// Deterministic fixed-point int32 atomic-accumulating MoE Down into L3-pinned slab acc[nb_loc][M][128] (2 WGs/CU).
template <class Op, int K2>
__device__ __forceinline__ void w4a8_moe_down_acc_body(const Exl3W4A8MoeDownAccArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int nb_loc = static_cast<int>(blockIdx.x), nb = a.nb0 + nb_loc;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const uint32_t* t_blk = uniform_ptr((a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                   : a.td_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    constexpr int kW32Words = 16 * (4 * K2 + w4a8_moe_pad<K2>());
    union StageMem {
        struct { int8_t xs[2][kW8MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; float sc[kW8MoeBM]; float sm[kW8MoeBM]; int tok[kW8MoeBM]; float wt[kW8MoeBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x), wave = uniform_i32(tid >> 5), lane = tid & 31;
    typename Op::Acc dot[kW8MoeMT];
    w4a8_moe_mirror_kloop<Op, K2, true>(sm.k, a.xd_q, t_blk, a.stride_k, first, cnt, a.K, dot, tid, wave, lane);

    const bool rok = tid < cnt;
    sm.e.sc[tid] = rok ? (kW8Scale * a.xd_scale[first + tid]) : 0.f;
    sm.e.sm[tid] = rok ? (kW8Bias * a.xd_sum[first + tid]) : 0.f;
    if (rok) {
        const int pair = a.members[first + tid];
        const int tok = (a.top_k == 8) ? (pair >> 3) : (pair / a.top_k);
        const int slot = (a.top_k == 8) ? (pair & 7) : (pair - tok * a.top_k);
        sm.e.tok[tid] = tok;
        sm.e.wt[tid] = a.wts[static_cast<long long>(tok) * a.wts_stride + slot] * kW8AccScale;
    } else {
        sm.e.tok[tid] = 0;
        sm.e.wt[tid] = 0.f;
    }
    lds_barrier();

    const int h = lane >> 4, col = wave * 16 + (lane & 15), col0 = nb * 128 + 4 * lane;
    float sv0[4];
    load4_f16(a.svh_d + static_cast<long long>(e) * a.D, col0, sv0);
#pragma unroll
    for (int j = 0; j < 4; ++j) sv0[j] *= kHadScale;

    const float fast_lim = (a.top_k <= 8) ? kW8FastLim8 : static_cast<float>((0x7fffffff / (a.top_k > 1 ? a.top_k : 1)) - 256);

#pragma clang loop unroll(full)
    for (int i = 0; i < kW8MoeMT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
        const int rbase = 16 * i + 8 * h;
        const f32x4 sc0 = *reinterpret_cast<const f32x4*>(sm.e.sc + rbase);
        const f32x4 sc1 = *reinterpret_cast<const f32x4*>(sm.e.sc + rbase + 4);
        const f32x4 sm0 = *reinterpret_cast<const f32x4*>(sm.e.sm + rbase);
        const f32x4 sm1 = *reinterpret_cast<const f32x4*>(sm.e.sm + rbase + 4);
        const float scv[8] = {sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3]};
        const float smv[8] = {sm0[0], sm0[1], sm0[2], sm0[3], sm1[0], sm1[1], sm1[2], sm1[3]};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = 8 * h + r;
            sm.e.epi[eb][rloc][col ^ ((rloc & 1) << 4)] = __builtin_fmaf(scv[r], static_cast<float>(dot[i][r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const int col_lds = (4 * lane) ^ ((rloc & 1) << 4);
                const f32x4 u4 = *reinterpret_cast<const f32x4*>(sm.e.epi[eb][rloc] + col_lds);
                float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                fwht128(v, lane);
                const float ws = sm.e.wt[row];
                const int tok = sm.e.tok[row];
                const long long row_id = static_cast<long long>(nb_loc) * a.M + tok;
                const long long off = row_id * 128 + 4 * lane;
                float sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[j] = (v[j] * sv0[j]) * ws;
                const float ssum = (fabsf(sc[0]) + fabsf(sc[1])) + (fabsf(sc[2]) + fabsf(sc[3]));
                int* dst = a.acc + off;
                if (__builtin_expect(__ballot(!(ssum <= fast_lim)) == 0u, 1)) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __hip_atomic_fetch_add(dst + j, __float2int_rn(sc[j]), __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
                    }
                } else {
                    bool wrote_ovf = false;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (fabsf(sc[j]) <= fast_lim) {
                            __hip_atomic_fetch_add(dst + j, __float2int_rn(sc[j]), __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT);
                        } else {
                            const float cl = fminf(fmaxf(sc[j], -kW8AccClamp), kW8AccClamp);
                            const long long q = static_cast<long long>(rintf(cl));
                            const uint32_t idx = __hip_atomic_fetch_add(&a.ovf_count[a.slice_idx], 1u, __ATOMIC_RELAXED,
                                                                        __HIP_MEMORY_SCOPE_AGENT);
                            if (idx < kW8OvfCap) a.ovf_log[idx] = {q, static_cast<uint32_t>(off + j), 0u};
                            wrote_ovf = true;
                        }
                    }
                    if (__ballot(wrote_ovf) != 0u && lane == 0) {
                        __hip_atomic_store(&a.ovf_row[row_id], static_cast<uint8_t>(1u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// Slim HC combine consuming L3-hot int32 acc[nb_loc][M][128] + sparse int64 overflow log; intermediate slices zero in place, final slice skips zeroing, and NT h/shared loads+stores preserve L3 xd_q across slices.
__device__ __forceinline__ void w4a8_moe_combine_hc_i32_body(const Exl3W4A8MoeCombineI32Args& a) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb_loc = static_cast<int>(blockIdx.x) * 4 + wave;
    const int row = a.m0 + static_cast<int>(blockIdx.y);
    if (nb_loc >= a.nb_slice || row >= a.M) return;
    const int nb = a.nb0 + nb_loc, nb_d = a.D >> 7, col = nb * 128 + 4 * lane;
    const bool has_next_slice = (a.nb0 + a.nb_slice < nb_d);

    const long long row_id = static_cast<long long>(nb_loc) * a.M + row;
    const long long aoff = row_id * 128 + 4 * lane;
    u32x4* ap = reinterpret_cast<u32x4*>(a.acc + aoff);
    const u32x4 av = *ap;
    if (has_next_slice) *ap = u32x4{0, 0, 0, 0};

    float acc[4];
    const uint32_t n_ovf = (a.ovf_count != nullptr) ? a.ovf_count[a.slice_idx] : 0u;
    if (__builtin_expect(n_ovf == 0u || a.ovf_row[row_id] == 0u, 1)) {
        acc[0] = static_cast<float>(static_cast<int>(av[0])) * kW8AccInv;
        acc[1] = static_cast<float>(static_cast<int>(av[1])) * kW8AccInv;
        acc[2] = static_cast<float>(static_cast<int>(av[2])) * kW8AccInv;
        acc[3] = static_cast<float>(static_cast<int>(av[3])) * kW8AccInv;
    } else {
        if (has_next_slice && lane == 0) a.ovf_row[row_id] = 0u;
        long long s[4] = {
            static_cast<long long>(static_cast<int>(av[0])),
            static_cast<long long>(static_cast<int>(av[1])),
            static_cast<long long>(static_cast<int>(av[2])),
            static_cast<long long>(static_cast<int>(av[3])),
        };
        const uint32_t base_off = static_cast<uint32_t>(aoff);
        const uint32_t lim = (n_ovf < kW8OvfCap) ? n_ovf : kW8OvfCap;
        for (uint32_t i = 0; i < lim; ++i) {
            const W8OvfEntry e = a.ovf_log[i];
            const uint32_t d = e.off - base_off;
            if (d < 4u) s[d] += e.val;
        }
        acc[0] = static_cast<float>(s[0]) * kW8AccInv;
        acc[1] = static_cast<float>(s[1]) * kW8AccInv;
        acc[2] = static_cast<float>(s[2]) * kW8AccInv;
        acc[3] = static_cast<float>(s[3]) * kW8AccInv;
    }
    if (a.shared != nullptr) {
        const float sw = (a.wts_stride > a.top_k) ? a.wts[static_cast<long long>(row) * a.wts_stride + a.top_k] : 1.f;
        float sh[4];
        if (a.shared_kind == 2) {
            const u32x2* sp = reinterpret_cast<const u32x2*>(
                static_cast<const uint16_t*>(a.shared) + static_cast<long long>(row) * a.D + col);
            const u32x2 u = __builtin_nontemporal_load(gl(sp));
            sh[0] = __uint_as_float((u[0] & 0xffffu) << 16);
            sh[1] = __uint_as_float(u[0] & 0xffff0000u);
            sh[2] = __uint_as_float((u[1] & 0xffffu) << 16);
            sh[3] = __uint_as_float(u[1] & 0xffff0000u);
        } else {
            load4(a.shared, a.shared_kind, static_cast<long long>(row) * a.D + col, sh);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += sh[j] * sw;
    }
    float b4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) b4[j] = rounded(acc[j], a.kind);

    const int h_rs = (a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.D);
    const long long h_ss = static_cast<long long>((a.h_stream_stride > 0) ? a.h_stream_stride : a.D);

    if (a.kind == 2 && a.streams == 4 && a.inject != nullptr) {
        uint16_t* hp = static_cast<uint16_t*>(a.h) + static_cast<long long>(row) * h_rs + col;
        u32x2 hr[4];
        float inj[4], sqs[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            hr[s] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hp + static_cast<long long>(s) * h_ss)));
            inj[s] = load(a.inject, 2, static_cast<long long>(row) * 4 + s);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float h4[4] = {
                __uint_as_float((hr[s][0] & 0xffffu) << 16), __uint_as_float(hr[s][0] & 0xffff0000u),
                __uint_as_float((hr[s][1] & 0xffffu) << 16), __uint_as_float(hr[s][1] & 0xffff0000u),
            };
            float hn[4], sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { hn[j] = bf16r(h4[j] + bf16r(b4[j] * inj[s])); sq += hn[j] * hn[j]; }
            const uint32_t lo = static_cast<uint32_t>(bf16_bits(hn[0])) | (static_cast<uint32_t>(bf16_bits(hn[1])) << 16);
            const uint32_t hi = static_cast<uint32_t>(bf16_bits(hn[2])) | (static_cast<uint32_t>(bf16_bits(hn[3])) << 16);
            __builtin_nontemporal_store(u32x2{lo, hi}, reinterpret_cast<u32x2*>(hp + static_cast<long long>(s) * h_ss));
            sqs[s] = sq;
        }
        if (a.part_sq != nullptr) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float tot = wave_sum_f32(sqs[s]);
                if (lane == 0) a.part_sq[(static_cast<long long>(row) * 4 + s) * nb_d + nb] = tot;
            }
        }
    } else {
        for (int s = 0; s < a.streams; ++s) {
            const long long hat = static_cast<long long>(row) * h_rs + static_cast<long long>(s) * h_ss + col;
            float h4[4];
            load4(a.h, a.kind, hat, h4);
            const float inj = (a.inject != nullptr) ? load(a.inject, a.kind, static_cast<long long>(row) * a.streams + s) : 1.f;
            float hn[4], sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float add = (a.inject != nullptr) ? rounded(b4[j] * inj, a.kind) : b4[j];
                hn[j] = rounded(h4[j] + add, a.kind);
                sq += hn[j] * hn[j];
            }
            store4_out(a.h, a.kind, hat, hn);
            if (a.part_sq != nullptr) {
                const float tot = wave_sum_f32(sq);
                if (lane == 0) a.part_sq[(static_cast<long long>(row) * a.streams + s) * nb_d + nb] = tot;
            }
        }
    }
}

}  // namespace exl3
}  // namespace tf
