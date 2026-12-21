#pragma once
// Volta sm_70 HMMA.884 prefill tile helper for SiOQ v0.9.8 HSQ4_GAUSS_G16.
#include "sioq_hsq4_common.cuh"

namespace tf_sioq_hsq4 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
template <bool BLK128, bool FULL_TILE>
static __device__ __forceinline__ void hsq4_g16_sm70_prefill_body(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    uint8_t* __restrict__ sm_buf,
    const uint16_t* __restrict__ sm_tab_h,
    float (*sm_as)[128],
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int WM = 4, WN = 2;
    constexpr int BM = 32 * WM; // 128
    constexpr int BN = 32 * WN; // 64
    constexpr int T  = WM * WN * 32; // 256
    constexpr int A_ITER = (BM * 4) / T; // 2
    constexpr int B_ITER = (BN * 4) / T; // 1
    constexpr int SB = (BM + BN) * 64;   // 12288

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp % WM;
    const int wn   = warp / WM;
    const int q    = (lane >> 2) & 3;
    const int ra   = (lane & 3) | ((lane >> 2) & 4);
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const uint32_t nb = K >> 7u;
    const int steps = static_cast<int>(K >> 5u);
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride  = static_cast<size_t>(K >> 5u);

    const uint32_t s0 = sm70_saddr(sm_buf);
    uint32_t a_off[2], b_off[2];
    int a_swz[2], b_swz[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r = 32 * wm + 16 * mi + 8 * (q & 1) + ra;
        a_off[mi] = static_cast<uint32_t>(r * 64);
        a_swz[mi] = sm70_swz(r);
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = 32 * wn + 16 * ni + 8 * (q >> 1) + ra;
        b_off[ni] = static_cast<uint32_t>(BM * 64 + c * 64);
        b_swz[ni] = sm70_swz(c);
    }
    const int lr = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = 2 * ((lane >> 1) & 1);

    float iacc[4][8];
    union {
        float   f[4][8];
        int32_t i[4][8];
    } acc;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            iacc[t][j] = 0.0f;
            if constexpr (BLK128) acc.f[t][j] = 0.0f;
            else acc.i[t][j] = 0;
        }
    }

    uint2    sa[A_ITER];
    uint32_t sbl[B_ITER];
    uint8_t  sbs[B_ITER];

    auto fetch = [&](int s) {
        const int k0 = s * 32;
#pragma unroll
        for (int i = 0; i < A_ITER; ++i) {
            const int ci = tid + i * T;
            const int r = ci >> 2, c = ci & 3;
            const int gr = row0 + r;
            sa[i] = (FULL_TILE || gr < static_cast<int>(M))
                  ? __ldg(reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(gr) * K + k0 + 8 * c))
                  : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < B_ITER; ++i) {
            const int ci = tid + i * T;
            const int col = ci >> 2, c = ci & 3;
            const int gc = col0 + col;
            if (FULL_TILE || gc < static_cast<int>(N)) {
                const uint8_t* pw = hsq_codes + static_cast<size_t>(gc) * code_stride;
                const int gk = k0 + 8 * c;
                sbl[i] = __ldg(reinterpret_cast<const uint32_t*>(pw + (gk >> 1)));
                sbs[i] = __ldg(sub_u4 + static_cast<size_t>(gc) * sub_stride + static_cast<size_t>(s));
            } else {
                sbl[i] = 0u;
                sbs[i] = 0u;
            }
        }
    };

    auto store = [&](int buf) {
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
#pragma unroll
        for (int i = 0; i < A_ITER; ++i) {
            const int ci = tid + i * T;
            const int r = ci >> 2, c = ci & 3;
            sm70_sts128(base + static_cast<uint32_t>(r * 64 + 16 * (c ^ sm70_swz(r))),
                        sm70_i8x8_to_f16x8(sa[i]));
        }
#pragma unroll
        for (int i = 0; i < B_ITER; ++i) {
            const int ci = tid + i * T;
            const int col = ci >> 2, c = ci & 3;
            const uint32_t mg4 = (c & 2) ? static_cast<uint32_t>(sbs[i] >> 4u)
                                         : static_cast<uint32_t>(sbs[i] & 0x0Fu);
            const uint4 bh = (FULL_TILE || col0 + col < static_cast<int>(N))
                ? sm70_hsq4_g16_x8_to_f16x8(sm_tab_h, sbl[i], mg4)
                : make_uint4(0u, 0u, 0u, 0u);
            sm70_sts128(base + static_cast<uint32_t>(BM * 64 + col * 64 + 16 * (c ^ sm70_swz(col))), bh);
        }
    };

    fetch(0);
    store(0);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        if (s + 1 < steps) fetch(s + 1);

        if constexpr (BLK128) {
            if ((s & 3) == 2 && s + 2 < steps) {
                const uint32_t nkb = static_cast<uint32_t>((s >> 2) + 1);
                const int sbuf = static_cast<int>(nkb & 1u);
                if (tid < BM) {
                    sm_as[sbuf][tid] = (FULL_TILE || row0 + tid < static_cast<int>(M))
                        ? __ldg(act_scales + static_cast<size_t>(row0 + tid) * nb + nkb)
                        : 0.0f;
                }
            }
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 bf[2], af[2];
            bf[0] = sm70_lds128(base + b_off[0] + static_cast<uint32_t>(16 * (c ^ b_swz[0])));
            bf[1] = sm70_lds128(base + b_off[1] + static_cast<uint32_t>(16 * (c ^ b_swz[1])));
            af[0] = sm70_lds128(base + a_off[0] + static_cast<uint32_t>(16 * (c ^ a_swz[0])));
            af[1] = sm70_lds128(base + a_off[1] + static_cast<uint32_t>(16 * (c ^ a_swz[1])));
            sm70_mma884(iacc[0], af[0].x, af[0].y, bf[0].x, bf[0].y);
            sm70_mma884(iacc[1], af[0].x, af[0].y, bf[1].x, bf[1].y);
            sm70_mma884(iacc[2], af[1].x, af[1].y, bf[0].x, bf[0].y);
            sm70_mma884(iacc[3], af[1].x, af[1].y, bf[1].x, bf[1].y);
            sm70_mma884(iacc[0], af[0].z, af[0].w, bf[0].z, bf[0].w);
            sm70_mma884(iacc[1], af[0].z, af[0].w, bf[1].z, bf[1].w);
            sm70_mma884(iacc[2], af[1].z, af[1].w, bf[0].z, bf[0].w);
            sm70_mma884(iacc[3], af[1].z, af[1].w, bf[1].z, bf[1].w);
        }

        if ((s & 3) == 3) {
            if constexpr (BLK128) {
                const int sbuf = (s >> 2) & 1;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int rl0 = 32 * wm + 16 * mi + 8 * (q & 1) + lr;
                    const float a0 = sm_as[sbuf][rl0];
                    const float a1 = sm_as[sbuf][rl0 + 2];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        float* it = iacc[2 * mi + ni];
                        float* ft = acc.f[2 * mi + ni];
                        ft[0] = __fadd_rn(ft[0], __fmul_rn(it[0], a0));
                        ft[1] = __fadd_rn(ft[1], __fmul_rn(it[1], a0));
                        ft[2] = __fadd_rn(ft[2], __fmul_rn(it[2], a1));
                        ft[3] = __fadd_rn(ft[3], __fmul_rn(it[3], a1));
                        ft[4] = __fadd_rn(ft[4], __fmul_rn(it[4], a0));
                        ft[5] = __fadd_rn(ft[5], __fmul_rn(it[5], a0));
                        ft[6] = __fadd_rn(ft[6], __fmul_rn(it[6], a1));
                        ft[7] = __fadd_rn(ft[7], __fmul_rn(it[7], a1));
#pragma unroll
                        for (int j = 0; j < 8; ++j) it[j] = 0.0f;
                    }
                }
            } else {
                // Exact int32 accumulation per K=128 block (|d_kb| <= 2^21 << 2^24 is exact in FP32).
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc.i[t][j] += __float2int_rn(iacc[t][j]);
                        iacc[t][j] = 0.0f;
                    }
                }
            }
        }

        if (s + 1 < steps) {
            store(buf ^ 1);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = row0 + 32 * wm + 16 * mi + 8 * (q & 1) + lr;
        const int gr1 = gr0 + 2;
        const float as0 = (!BLK128 && (FULL_TILE || gr0 < static_cast<int>(M))) ? __ldg(act_scales + gr0) : 0.0f;
        const float as1 = (!BLK128 && (FULL_TILE || gr1 < static_cast<int>(M))) ? __ldg(act_scales + gr1) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gc0 = col0 + 32 * wn + 16 * ni + 8 * (q >> 1) + cc;
            const float w0 = (FULL_TILE || gc0 + 0 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 0)) : 0.0f;
            const float w1 = (FULL_TILE || gc0 + 1 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 1)) : 0.0f;
            const float w4 = (FULL_TILE || gc0 + 4 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 4)) : 0.0f;
            const float w5 = (FULL_TILE || gc0 + 5 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 5)) : 0.0f;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            if constexpr (BLK128) {
                const float* ft = acc.f[2 * mi + ni];
                v0 = __fmul_rn(ft[0], w0);
                v1 = __fmul_rn(ft[1], w1);
                v2 = __fmul_rn(ft[2], w0);
                v3 = __fmul_rn(ft[3], w1);
                v4 = __fmul_rn(ft[4], w4);
                v5 = __fmul_rn(ft[5], w5);
                v6 = __fmul_rn(ft[6], w4);
                v7 = __fmul_rn(ft[7], w5);
            } else {
                const int32_t* it = acc.i[2 * mi + ni];
                v0 = __fmul_rn(__fmul_rn(static_cast<float>(it[0]), as0), w0);
                v1 = __fmul_rn(__fmul_rn(static_cast<float>(it[1]), as0), w1);
                v2 = __fmul_rn(__fmul_rn(static_cast<float>(it[2]), as1), w0);
                v3 = __fmul_rn(__fmul_rn(static_cast<float>(it[3]), as1), w1);
                v4 = __fmul_rn(__fmul_rn(static_cast<float>(it[4]), as0), w4);
                v5 = __fmul_rn(__fmul_rn(static_cast<float>(it[5]), as0), w5);
                v6 = __fmul_rn(__fmul_rn(static_cast<float>(it[6]), as1), w4);
                v7 = __fmul_rn(__fmul_rn(static_cast<float>(it[7]), as1), w5);
            }
            if constexpr (FULL_TILE) {
                float* r0 = out_C + static_cast<size_t>(gr0) * N + gc0;
                float* r1 = out_C + static_cast<size_t>(gr1) * N + gc0;
                r0[0] = v0; r0[1] = v1; r0[4] = v4; r0[5] = v5;
                r1[0] = v2; r1[1] = v3; r1[4] = v6; r1[5] = v7;
            } else {
                if (gr0 < static_cast<int>(M)) {
                    if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 0] = v0;
                    if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 1] = v1;
                    if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 4] = v4;
                    if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 5] = v5;
                }
                if (gr1 < static_cast<int>(M)) {
                    if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 0] = v2;
                    if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 1] = v3;
                    if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 4] = v6;
                    if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 5] = v7;
                }
            }
        }
    }
}
#endif

} // namespace tf_sioq_hsq4
