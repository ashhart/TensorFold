#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "common/attn_tc.cuh"
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"

// Bidirectional rectangular BF16 FlashAttention-2 (D=128 and D=64) over unpacked [T, H, D] layouts.
namespace tf_ltx2_fa2 {

using qmm_frag::commit;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;
using qmm_frag::mma;
using qmm_frag::mma0;
using tf_attn_tc::pack;
using tf_attn_tc::sw;
using tf_attn_tc::texp;
using tf_common::cp_wait;

constexpr int BN = 64;

template <int D, int WARPS>
__device__ __forceinline__ void fa2_rect_body(const __nv_bfloat16* __restrict__ q,
                                              const __nv_bfloat16* __restrict__ k,
                                              const __nv_bfloat16* __restrict__ v,
                                              __nv_bfloat16* __restrict__ out,
                                              int T_q, int T_kv, int H, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int THREADS = 32 * WARPS;
    constexpr int C = D / 8;
    constexpr int K16 = D / 16;
    constexpr int NB = D / 8;
    constexpr int SLOT_U4 = BN * C;

    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    if (T_q <= 0 || H <= 0 || hd >= H || row0 >= T_q) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;
    const int mt = lane >> 3;
    const int wrow = row0 + warp * 16;
    const int r0 = wrow + g;
    const int r1 = r0 + 8;

    if (T_kv <= 0) {
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int d = 8 * i + 2 * qd;
            if (r0 < T_q) *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = 0u;
            if (r1 < T_q) *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = 0u;
        }
        return;
    }

    extern __shared__ uint4 smem[];
    auto slot_ptr = [&](int s) -> uint4* { return smem + s * SLOT_U4; };

    const float sc_val = (scale > 0.0f) ? scale : rsqrtf(static_cast<float>(D));
    const int tiles = (T_kv + BN - 1) / BN;
    const int full_tiles = T_kv / BN;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0, bool check_bounds) {
        if (check_bounds) {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                const bool in = key < T_kv;
                const int safe_key = in ? key : 0;
                cp16z(dst + sw<D>(r, c), src + ((int64_t)safe_key * H + hd) * D + c * 8, in);
            }
        } else {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                cp16z(dst + sw<D>(r, c), src + ((int64_t)key * H + hd) * D + c * 8, true);
            }
        }
    };

    // Prologue stages K0 into slot 0 and V0 into slot 1 while Q loads into registers.
    stage_tile(slot_ptr(0), k, 0, full_tiles == 0);
    commit();
    stage_tile(slot_ptr(1), v, 0, full_tiles == 0);
    commit();

    uint32_t qa[K16][4];
    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r0, T_q - 1) * H + hd) * D);
    const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r1, T_q - 1) * H + hd) * D);
#pragma unroll
    for (int kk = 0; kk < K16; ++kk) {
        qa[kk][0] = (r0 < T_q) ? q0[8 * kk + qd] : 0u;
        qa[kk][1] = (r1 < T_q) ? q1[8 * kk + qd] : 0u;
        qa[kk][2] = (r0 < T_q) ? q0[8 * kk + qd + 4] : 0u;
        qa[kk][3] = (r1 < T_q) ? q1[8 * kk + qd + 4] : 0u;
    }

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* ks = slot_ptr(sk);

        float sc[8][4];
#pragma unroll
        for (int kk = 0; kk < K16; ++kk) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<D>(8 * (n + (mt >> 1)) + (lane & 7), 2 * kk + (mt & 1)));
                if (kk == 0) {
                    mma0(sc[n], qa[kk], b[0], b[1]);
                    mma0(sc[n + 1], qa[kk], b[2], b[3]);
                } else {
                    mma(sc[n], qa[kk], b[0], b[1]);
                    mma(sc[n + 1], qa[kk], b[2], b[3]);
                }
            }
        }

        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (t < full_tiles) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sc[n][0] = __fmul_rn(sc[n][0], sc_val);
                sc[n][1] = __fmul_rn(sc[n][1], sc_val);
                sc[n][2] = __fmul_rn(sc[n][2], sc_val);
                sc[n][3] = __fmul_rn(sc[n][3], sc_val);
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
        } else {
            const int kb = t * BN + 2 * qd;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < T_kv) ? __fmul_rn(sc[n][0], sc_val) : -INFINITY;
                sc[n][1] = (c + 1 < T_kv) ? __fmul_rn(sc[n][1], sc_val) : -INFINITY;
                sc[n][2] = (c < T_kv) ? __fmul_rn(sc[n][2], sc_val) : -INFINITY;
                sc[n][3] = (c + 1 < T_kv) ? __fmul_rn(sc[n][3], sc_val) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float n0 = fmaxf(m0, tm0);
        const float n1 = fmaxf(m1, tm1);
        const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
        const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
        const float a0 = chg0 ? ((m0 == -INFINITY) ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = chg1 ? ((m1 == -INFINITY) ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;

        float c0 = 0.0f, c1 = 0.0f;
        if (t < full_tiles) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sc[n][0] = texp(__fsub_rn(sc[n][0], n0));
                sc[n][1] = texp(__fsub_rn(sc[n][1], n0));
                sc[n][2] = texp(__fsub_rn(sc[n][2], n1));
                sc[n][3] = texp(__fsub_rn(sc[n][3], n1));
                c0 = __fadd_rn(c0, __fadd_rn(sc[n][0], sc[n][1]));
                c1 = __fadd_rn(c1, __fadd_rn(sc[n][2], sc[n][3]));
            }
        } else {
            const int kb = t * BN + 2 * qd;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < T_kv) ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
                sc[n][1] = (c + 1 < T_kv) ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
                sc[n][2] = (c < T_kv) ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
                sc[n][3] = (c + 1 < T_kv) ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
                c0 = __fadd_rn(c0, __fadd_rn(sc[n][0], sc[n][1]));
                c1 = __fadd_rn(c1, __fadd_rn(sc[n][2], sc[n][3]));
            }
        }

        c0 = __fadd_rn(c0, __shfl_xor_sync(0xffffffffu, c0, 1));
        c0 = __fadd_rn(c0, __shfl_xor_sync(0xffffffffu, c0, 2));
        c1 = __fadd_rn(c1, __shfl_xor_sync(0xffffffffu, c1, 1));
        c1 = __fadd_rn(c1, __shfl_xor_sync(0xffffffffu, c1, 2));

        if (t == 0) {
            l0 = c0;
            l1 = c1;
        } else {
            l0 = chg0 ? __fmaf_rn(l0, a0, c0) : __fadd_rn(l0, c0);
            l1 = chg1 ? __fmaf_rn(l1, a1, c1) : __fadd_rn(l1, c1);
            if (chg0) {
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    o[i][0] = __fmul_rn(o[i][0], a0);
                    o[i][1] = __fmul_rn(o[i][1], a0);
                }
            }
            if (chg1) {
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    o[i][2] = __fmul_rn(o[i][2], a1);
                    o[i][3] = __fmul_rn(o[i][3], a1);
                }
            }
        }
        m0 = n0;
        m1 = n1;

        uint32_t pa[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

        if (t + 1 < tiles) {
            stage_tile(slot_ptr(sfree), k, (t + 1) * BN, (t + 1) >= full_tiles);
        }
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vs = slot_ptr(sv);

#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<D>(16 * kg + 8 * (mt & 1) + (lane & 7), i + (mt >> 1)));
                mma(o[i], pa[kg], b[0], b[1]);
                mma(o[i + 1], pa[kg], b[2], b[3]);
            }
        }

        if (t + 1 < tiles) {
            stage_tile(slot_ptr(sk), v, (t + 1) * BN, (t + 1) >= full_tiles);
        }
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? __fdiv_rn(1.0f, l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __fdiv_rn(1.0f, l1) : 0.0f;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < T_q) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) =
                pack(__fmul_rn(o[i][0], inv0), __fmul_rn(o[i][1], inv0));
        }
        if (r1 < T_q) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) =
                pack(__fmul_rn(o[i][2], inv1), __fmul_rn(o[i][3], inv1));
        }
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)T_q;
    (void)T_kv;
    (void)H;
    (void)scale;
#endif
}

}  // namespace tf_ltx2_fa2

// Bidirectional FA2 D=128 (video SA/CA, connector); grid (ceil(T_q/64), H), block 128, smem 48 KiB.
extern "C" __global__ void __launch_bounds__(128, 2)
ltx2_fa2_d128(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
              const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
              int T_q, int T_kv, int H, float scale) {
    tf_ltx2_fa2::fa2_rect_body<128, 4>(q, k, v, out, T_q, T_kv, H, scale);
}

// Bidirectional FA2 D=64 (audio SA/CA, A2V/V2A, connector); grid (ceil(T_q/64), H), block 128, smem 24 KiB.
extern "C" __global__ void __launch_bounds__(128, 2)
ltx2_fa2_d64(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
             const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
             int T_q, int T_kv, int H, float scale) {
    tf_ltx2_fa2::fa2_rect_body<64, 4>(q, k, v, out, T_q, T_kv, H, scale);
}
