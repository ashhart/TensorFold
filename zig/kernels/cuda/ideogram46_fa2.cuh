#pragma once
// Non-causal BF16 FlashAttention-2 for D=256 (H=18, BN=32, Q staged in SMEM).
namespace tf_id46_fa2 {

using qmm_frag::commit;
using qmm_frag::cp16;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;
using qmm_frag::mma;
using tf_common::cp_wait;

__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

constexpr int D = 256;
constexpr int BN = 32;
constexpr int C = D / 8;        // 32 uint4s per BF16 row
constexpr int K16 = D / 16;     // 16 MMA K-slices
constexpr int NB = D / 8;       // 32 MMA N-tiles (o[32][4])
constexpr int SLOT_U4 = BN * C; // 1024 uint4s = 16 KiB
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ int sw(int r, int c) { return r * C + (c ^ (r & 7)); }

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

template <int WARPS>
__device__ __forceinline__ void fa2_d256_body(const __nv_bfloat16* __restrict__ q,
                                              const __nv_bfloat16* __restrict__ kc,
                                              const __nv_bfloat16* __restrict__ vc,
                                              __nv_bfloat16* __restrict__ out,
                                              int L, int H, float scale) {
    constexpr int THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    auto slot_ptr = [&](int s) -> uint4* { return smem + s * SLOT_U4; };
    uint4* q_smem = smem + 3 * SLOT_U4; // 4096 u4? For w4: 64*32 = 2048 u4 = 32 KiB -> total 80 KiB

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const int tiles = (L + BN - 1) / BN;
    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0, bool tail) {
        if (!tail) {
#pragma unroll
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                cp16(dst + sw(r, c), src + ((int64_t)(key0 + r) * H + hd) * D + c * 8);
            }
        } else {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                const bool in = key < L;
                const int safe_key = in ? key : 0;
                cp16z(dst + sw(r, c), src + ((int64_t)safe_key * H + hd) * D + c * 8, in);
            }
        }
    };

    for (int i = threadIdx.x; i < WARPS * 16 * C; i += THREADS) {
        const int r = i / C;
        const int c = i % C;
        const int qr = row0 + r;
        cp16z(q_smem + sw(r, c), q + ((int64_t)min(qr, L - 1) * H + hd) * D + c * 8, qr < L);
    }
    commit();
    cp_wait<0>();
    __syncthreads();

    stage_tile(slot_ptr(0), kc, 0, full_tiles == 0);
    commit();
    if (tiles > 0) stage_tile(slot_ptr(1), vc, 0, full_tiles == 0);
    commit();

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const uint4* qw_smem = q_smem + warp * 16 * C;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* ks = slot_ptr(sk);

        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;

#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t qa[4];
            ldmatrix4(qa, qw_smem + sw(lane % 16, 2 * k + (lane >> 4)));
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                mma(sc[n], qa, b[0], b[1]);
                mma(sc[n + 1], qa, b[2], b[3]);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;

            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                sc[n][0] = ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s));
                sc[n][1] = ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s));
                sc[n][2] = ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s));
                sc[n][3] = ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s));
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        } else {
            const int kb = t * BN + 2 * qd;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                if (c >= L) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= L) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s)) : 0.0f;
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        }

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

        if (t + 1 < tiles) stage_tile(slot_ptr(sfree), kc, (t + 1) * BN, (t + 1) == tiles - 1);
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vs = slot_ptr(sv);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw(16 * kg + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[kg], b[0], b[1]);
                mma(o[i + 1], pa[kg], b[2], b[3]);
            }
        }

        if (t + 1 < tiles) stage_tile(slot_ptr(sk), vc, (t + 1) * BN, (t + 1) == tiles - 1);
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < L) {
            const __nv_bfloat162 pv = __floats2bfloat162_rn(o[i][0] * inv0, o[i][1] * inv0);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
        }
        if (r1 < L) {
            const __nv_bfloat162 pv = __floats2bfloat162_rn(o[i][2] * inv1, o[i][3] * inv1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
        }
    }
}

}  // namespace tf_id46_fa2

extern "C" __global__ void __launch_bounds__(128, 1)
tf_id46_fa2_bf16_d256_w4(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                         const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                         int L, int H, float scale) {
    tf_id46_fa2::fa2_d256_body<4>(q, kc, vc, out, L, H, scale);
}
