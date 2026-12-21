// SiOQ v0.9.8 HSQ4_GAUSS_G16 blk128 and per-row rotated decode kernels (sm_70+).
#include "sioq_hsq4_common.cuh"

namespace tf_sioq_hsq4 {

template <int MAX_M, bool BLK128>
static __device__ __forceinline__ void hsq4_g16_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    // Volta sm_70 optimized decode path:
    if (N == 0u || K == 0u) return;
    constexpr int BLKS_PER_ITER = 8;
    constexpr int K_PER_ITER = BLKS_PER_ITER * 128; // 1024

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5u;          // 0..3
    const uint32_t lane     = tid & 31u;          // 0..31
    const uint32_t sub_id   = lane >> 2u;         // 0..7
    const uint32_t sub_lane = lane & 3u;          // 0..3

    __shared__ uint2 sm_half[16];
    if (tid < 16u) {
        const int8_t* p = d_hsq4_g16_tab + (tid << 4u) + 8u;
        const uint32_t tx = static_cast<uint32_t>(static_cast<uint8_t>(p[0]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24u);
        const uint32_t ty = static_cast<uint32_t>(static_cast<uint8_t>(p[4]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[5])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[6])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[7])) << 24u);
        sm_half[tid] = make_uint2(tx, ty);
    }
    __syncthreads();

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t n_iters = nb >> 3u; // nb / 8
    const uint32_t base_c_off = lane << 4u; // 16 B (32 nibbles) per lane
    const uint32_t base_k     = lane << 5u; // 32 K elements per lane
    const uint32_t n_base     = blockIdx.x * 8u + warp_id * 2u;

#pragma unroll 1
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        const uint32_t n = n_base + ri;
        if (n >= N) return; // warp-uniform!

        const uint8_t* codes_row = hsq_codes + static_cast<size_t>(n) * (K >> 1u);
        const uint8_t* sub_row = sub_u4 + static_cast<size_t>(n) * (K >> 5u);
        const float super_w = (lane == 0u) ? f16_to_f32(__ldg(super_f16 + n)) : 0.0f;

        float facc[MAX_M];
        int32_t iacc[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            facc[m] = 0.0f;
            iacc[m] = 0;
        }

        if (n_iters > 0u) {
            uint4 c_cur = __ldcs(reinterpret_cast<const uint4*>(codes_row + base_c_off));
            uint8_t sb_cur = __ldcs(sub_row + lane);
            float as_cur = (BLK128 && MAX_M == 1 && sub_lane == 0u) ? __ldg(act_scales + sub_id) : 0.0f;
#pragma unroll 1
            for (uint32_t it = 0u; it < n_iters; ++it) {
                uint4 c_nxt;
                uint8_t sb_nxt = 0u;
                float as_nxt = 0.0f;
                if (it + 1u < n_iters) {
                    const uint32_t nit = it + 1u;
                    c_nxt = __ldcs(reinterpret_cast<const uint4*>(codes_row + nit * (K_PER_ITER >> 1u) + base_c_off));
                    sb_nxt = __ldcs(sub_row + nit * 32u + lane);
                    if constexpr (BLK128 && MAX_M == 1) {
                        if (sub_lane == 0u) as_nxt = __ldg(act_scales + nit * BLKS_PER_ITER + sub_id);
                    }
                }
                const uint32_t kb = it << 3u;
                const uint32_t k_idx = it * K_PER_ITER + base_k;
                const uint2 t0 = sm_half[sb_cur & 0x0Fu];
                const uint2 t1 = sm_half[sb_cur >> 4u];

                if constexpr (MAX_M == 1) {
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_i8 + k_idx));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(act_i8 + k_idx + 16u));
                    int32_t d = 0;
                    d = __dp4a(static_cast<int>(a0.x), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a0.y), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u)),    d);
                    d = __dp4a(static_cast<int>(a0.z), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a0.w), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u)),    d);
                    d = __dp4a(static_cast<int>(a1.x), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a1.y), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u)),    d);
                    d = __dp4a(static_cast<int>(a1.z), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a1.w), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u)),    d);
                    if constexpr (BLK128) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                        const float term = (sub_lane == 0u) ? __fmul_rn(static_cast<float>(d), as_cur) : 0.0f;
#pragma unroll
                        for (int b = 0; b < BLKS_PER_ITER; ++b) {
                            const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 2));
                            if (lane == 0u) facc[0] = __fadd_rn(facc[0], tb);
                        }
                    } else {
                        iacc[0] += d;
                    }
                } else {
                    uint32_t w[8];
                    w[0] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu);
                    w[1] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u);
                    w[2] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu);
                    w[3] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u);
                    w[4] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu);
                    w[5] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u);
                    w[6] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu);
                    w[7] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (static_cast<uint32_t>(m) < M) {
                            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx));
                            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx + 16u));
                            int32_t d = 0;
                            d = __dp4a(static_cast<int>(a0.x), static_cast<int>(w[0]), d);
                            d = __dp4a(static_cast<int>(a0.y), static_cast<int>(w[1]), d);
                            d = __dp4a(static_cast<int>(a0.z), static_cast<int>(w[2]), d);
                            d = __dp4a(static_cast<int>(a0.w), static_cast<int>(w[3]), d);
                            d = __dp4a(static_cast<int>(a1.x), static_cast<int>(w[4]), d);
                            d = __dp4a(static_cast<int>(a1.y), static_cast<int>(w[5]), d);
                            d = __dp4a(static_cast<int>(a1.z), static_cast<int>(w[6]), d);
                            d = __dp4a(static_cast<int>(a1.w), static_cast<int>(w[7]), d);
                            if constexpr (BLK128) {
                                d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                                d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                                float term = 0.0f;
                                if (sub_lane == 0u) {
                                    const float as_val = __ldg(act_scales + static_cast<size_t>(m) * nb + kb + sub_id);
                                    term = __fmul_rn(static_cast<float>(d), as_val);
                                }
#pragma unroll
                                for (int b = 0; b < BLKS_PER_ITER; ++b) {
                                    const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 2));
                                    if (lane == 0u) facc[m] = __fadd_rn(facc[m], tb);
                                }
                            } else {
                                iacc[m] += d;
                            }
                        }
                    }
                }
                c_cur = c_nxt;
                sb_cur = sb_nxt;
                as_cur = as_nxt;
            }
        }

        // Wide 4-block tail: handles nb % 8 >= 4 (e.g. K = 512, 6656, 19968, 11008).
        uint32_t kb_tail = n_iters << 3u;
        if constexpr (MAX_M == 1 || !BLK128) if (kb_tail + 4u <= nb) {
            const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(codes_row + kb_tail * 64u + (lane << 3u)));
            const uint8_t sb = __ldcs(sub_row + kb_tail * 4u + (lane >> 1u));
            const uint32_t mg4 = (lane & 1u) ? static_cast<uint32_t>(sb >> 4u) : static_cast<uint32_t>(sb & 0x0Fu);
            const uint2 t = sm_half[mg4];
            const uint32_t w0 = sm70_hsq4_g16_pack4_prmt(t, w2.x & 0xFFFFu);
            const uint32_t w1 = sm70_hsq4_g16_pack4_prmt(t, w2.x >> 16u);
            const uint32_t w2p = sm70_hsq4_g16_pack4_prmt(t, w2.y & 0xFFFFu);
            const uint32_t w3 = sm70_hsq4_g16_pack4_prmt(t, w2.y >> 16u);
            const uint32_t ko = (kb_tail << 7u) + (lane << 4u);
            const uint32_t sid4 = lane >> 3u;
            const uint32_t sl4  = lane & 7u;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint4 a16 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + ko));
                    int32_t d = __dp4a(static_cast<int>(a16.x), static_cast<int>(w0), 0);
                    d = __dp4a(static_cast<int>(a16.y), static_cast<int>(w1), d);
                    d = __dp4a(static_cast<int>(a16.z), static_cast<int>(w2p), d);
                    d = __dp4a(static_cast<int>(a16.w), static_cast<int>(w3), d);
                    if constexpr (BLK128) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                        float term = 0.0f;
                        if (sl4 == 0u) {
                            const float as_val = __ldg(act_scales + static_cast<size_t>(m) * nb + kb_tail + sid4);
                            term = __fmul_rn(static_cast<float>(d), as_val);
                        }
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 3));
                            if (lane == 0u) facc[m] = __fadd_rn(facc[m], tb);
                        }
                    } else {
                        iacc[m] += d;
                    }
                }
            }
            kb_tail += 4u;
        }

        // Remaining 0..3 tail blocks (e.g. K = 128, 256, 384, 640, 1408, 11008). 32 lanes x 4 weights = 128.
#pragma unroll 1
        for (uint32_t kb = kb_tail; kb < nb; ++kb) {
            const uint32_t g16 = lane >> 2u; // 0..7
            const uint8_t sub_byte = __ldg(sub_row + kb * 4u + (g16 >> 1u));
            const uint32_t mg4 = (g16 & 1u) ? static_cast<uint32_t>(sub_byte >> 4u) : static_cast<uint32_t>(sub_byte & 0x0Fu);
            const uint2 t = sm_half[mg4];
            const uint16_t w16 = __ldg(reinterpret_cast<const uint16_t*>(codes_row + kb * 64u + (lane << 1u)));
            const uint32_t w4 = sm70_hsq4_g16_pack4_prmt(t, w16);
            const uint32_t ko = (kb << 7u) + (lane << 2u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint32_t a4 = __ldg(reinterpret_cast<const uint32_t*>(act_i8 + static_cast<size_t>(m) * K + ko));
                    int32_t d = __dp4a(static_cast<int>(a4), static_cast<int>(w4), 0);
                    if constexpr (BLK128) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 16);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                        if (lane == 0u) {
                            const float as = __ldg(act_scales + static_cast<size_t>(m) * nb + kb);
                            facc[m] = __fadd_rn(facc[m], __fmul_rn(static_cast<float>(d), as));
                        }
                    } else {
                        iacc[m] += d;
                    }
                }
            }
        }

        if constexpr (!BLK128) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    int32_t s = iacc[m];
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 16);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 1);
                    iacc[m] = s;
                }
            }
        }

        if (lane == 0u) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    if constexpr (BLK128) {
                        out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(facc[m], super_w);
                    } else {
                        const float as = __ldg(act_scales + m);
                        out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[m]), as), super_w);
                    }
                }
            }
        }
    }
#else
    __shared__ int8_t sm_hsq4_tab[256];
    reinterpret_cast<uint16_t*>(sm_hsq4_tab)[threadIdx.x] =
        reinterpret_cast<const uint16_t*>(d_hsq4_g16_tab)[threadIdx.x];
    __syncthreads();
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_id = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const uint32_t n_base = blockIdx.x * 8u + warp_id * 2u;
    if (n_base >= N) return;
    const uint32_t n = n_base + half_id;
    const bool valid_n = (n < N);
    const uint32_t safe_n = valid_n ? n : 0u;

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t* codes32 = reinterpret_cast<const uint32_t*>(hsq_codes + static_cast<size_t>(safe_n) * (K >> 1u));
    const uint8_t* sub_row = sub_u4 + static_cast<size_t>(safe_n) * (K >> 5u);
    const float super_w = valid_n ? f16_to_f32(__ldg(super_f16 + safe_n)) : 0.0f;

    float facc[MAX_M];
    int32_t iacc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        facc[m] = 0.0f;
        iacc[m] = 0;
    }

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        // 8 consecutive weights per lane (offset = l16 * 8); 16-weight sub-scale group = l16 >> 1.
        const uint32_t g16 = l16 >> 1u;
        const uint8_t sub_byte = valid_n ? __ldg(sub_row + kb * 4u + (g16 >> 1u)) : 0u;
        const uint32_t mg4 = (g16 & 1u) ? static_cast<uint32_t>(sub_byte >> 4u) : static_cast<uint32_t>(sub_byte & 0x0Fu);
        const int8_t* rl = sm_hsq4_tab + (mg4 << 4u);
        const uint32_t w32 = valid_n ? __ldg(codes32 + kb * 16u + l16) : 0u;
        const uint32_t w0 = hsq4_g16_pack4(w32 & 0xFFFFu, rl);
        const uint32_t w1 = hsq4_g16_pack4(w32 >> 16u, rl);
        const uint32_t ko = (kb << 7u) + (l16 << 3u);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(m) * K + ko);
                int32_t d = __dp4a(static_cast<int>(a8.x), static_cast<int>(w0), 0);
                d = __dp4a(static_cast<int>(a8.y), static_cast<int>(w1), d);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (l16 == 0u && valid_n) {
                    if constexpr (BLK128) {
                        const float as = __ldg(act_scales + static_cast<size_t>(m) * nb + kb);
                        facc[m] = __fadd_rn(facc[m], __fmul_rn(static_cast<float>(d), as));
                    } else {
                        iacc[m] += d;
                    }
                }
            }
        }
    }

    if (l16 == 0u && valid_n) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                if constexpr (BLK128) {
                    out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(facc[m], super_w);
                } else {
                    const float as = __ldg(act_scales + m);
                    out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[m]), as), super_w);
                }
            }
        }
    }
#endif
}


} // namespace tf_sioq_hsq4

extern "C" {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
#define TF_HSQ4_DECODE_M1_LB __launch_bounds__(128, 10)
#else
#define TF_HSQ4_DECODE_M1_LB __launch_bounds__(128)
#endif
__global__ void TF_HSQ4_DECODE_M1_LB tf_sioq_hsq4_g16_decode_m1_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<1, true>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m4_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<4, true>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m8_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<8, true>(a, as, c, s, out, M, N, K);
}
__global__ void TF_HSQ4_DECODE_M1_LB tf_sioq_hsq4_g16_decode_m1_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<1, false>(a, as, c, s, out, M, N, K);
}
#undef TF_HSQ4_DECODE_M1_LB
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m4_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<4, false>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m8_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<8, false>(a, as, c, s, out, M, N, K);
}

} // extern "C"
