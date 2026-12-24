// SiOQ v0.9.8 HI6 + 64B int8 LUT and uniform HI6 decode kernels (sm_80+).
#include "sioq_hi6_common.cuh"

namespace tf_sioq_v098 {

template <int MAX_M, bool USE_LUT64>
static __device__ __forceinline__ void hi6_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const int8_t* lut64 = USE_LUT64 ? reinterpret_cast<const int8_t*>(hi_scales_packed) : nullptr;
    const uint16_t* scales_base = USE_LUT64
        ? reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u)
        : reinterpret_cast<const uint16_t*>(hi_scales_packed);
    const bool per_row_act = (flags & 1u) != 0u;
    const bool bf16_out = (flags & 2u) != 0u;

    if constexpr (MAX_M == 1) {
        const uint32_t n = blockIdx.x * 4u + warp_id;
        if (n >= N) return;
        const uint8_t* rp = hi6_codes + (size_t)n * row_stride;
        const uint16_t* sf = scales_base + (size_t)n * nb;
        float facc = 0.0f;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t k_idx = (kb << 7u) + (lane << 2u);
            const uint32_t lo16 = (uint32_t)(*reinterpret_cast<const uint16_t*>(rp + (k_idx >> 1u)));
            const uint32_t h8 = (uint32_t)rp[lo_bytes + (k_idx >> 2u)];
            const uint32_t w4 = hi6_pack4<USE_LUT64>(lut64, lo16, h8);
            const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_i8 + k_idx);
            int32_t d = __dp4a((int)a4, (int)w4, 0);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 16);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (lane == 0u) {
                const float ws = f16_to_f32(__ldg(sf + kb));
                if (per_row_act) {
                    facc = __fadd_rn(facc, __fmul_rn((float)d, ws));
                } else {
                    const float as = __ldg(act_scales + kb);
                    facc = __fadd_rn(facc, __fmul_rn(__fmul_rn((float)d, as), ws));
                }
            }
        }
        if (lane == 0u) {
            if (per_row_act) facc = __fmul_rn(facc, __ldg(act_scales));
            store_out_elem(out_C, n, facc, bf16_out);
        }
        return;
    } else {
        const uint32_t half_id = lane >> 4u;
        const uint32_t l16 = lane & 15u;
        const uint32_t n = blockIdx.x * 8u + warp_id * 2u + half_id;
        const bool valid_n = (n < N);
        const uint32_t safe_n = valid_n ? n : 0u;
        const uint8_t* rp = hi6_codes + (size_t)safe_n * row_stride;
        const uint16_t* sf = scales_base + (size_t)safe_n * nb;

        float facc[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) facc[m] = 0.0f;

        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t k_idx = (kb << 7u) + (l16 << 3u);
            const uint32_t lo32 = valid_n ? *reinterpret_cast<const uint32_t*>(rp + (k_idx >> 1u)) : 0u;
            const uint32_t hi16 = valid_n ? (uint32_t)(*reinterpret_cast<const uint16_t*>(rp + lo_bytes + (k_idx >> 2u))) : 0u;
            const uint32_t w0 = hi6_pack4<USE_LUT64>(lut64, lo32 & 0xFFFFu, hi16 & 0xFFu);
            const uint32_t w1 = hi6_pack4<USE_LUT64>(lut64, lo32 >> 16u, hi16 >> 8u);
            const float ws = valid_n ? f16_to_f32(__ldg(sf + kb)) : 0.0f;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + (size_t)m * K + k_idx);
                    int32_t d = __dp4a((int)a8.x, (int)w0, 0);
                    d = __dp4a((int)a8.y, (int)w1, d);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                    if (l16 == 0u && valid_n) {
                        if (per_row_act) {
                            facc[m] = __fadd_rn(facc[m], __fmul_rn((float)d, ws));
                        } else {
                            const float as = __ldg(act_scales + (size_t)m * nb + kb);
                            facc[m] = __fadd_rn(facc[m], __fmul_rn(__fmul_rn((float)d, as), ws));
                        }
                    }
                }
            }
        }
        if (l16 == 0u && valid_n) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    float v = facc[m];
                    if (per_row_act) v = __fmul_rn(v, __ldg(act_scales + m));
                    store_out_elem(out_C, (size_t)m * N + n, v, bf16_out);
                }
            }
        }
    }
}


} // namespace tf_sioq_v098

extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_hi6_lut64_decode_m1(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<1, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_lut64_decode_m4(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<4, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_lut64_decode_m8(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<8, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m1(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<1, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m4(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<4, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m8(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<8, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

#define TF_SIOQ_HI6_Q4_DEC(NAME, MAX_M, LUT) \
__global__ void __launch_bounds__(128) NAME( \
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales, \
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed, \
    void* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) { \
    tf_sioq_v098::hi6_decode_impl<MAX_M, LUT>(act_i8, act_scales, hi6_codes, hi_scales_packed, out_C, M, N, K, flags); \
}

TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_lut64_q4_decode_m1, 1, true)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_lut64_q4_decode_m4, 4, true)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_lut64_q4_decode_m8, 8, true)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_unif_q4_decode_m1,  1, false)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_unif_q4_decode_m4,  4, false)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_unif_q4_decode_m8,  8, false)
#undef TF_SIOQ_HI6_Q4_DEC

} // extern "C"
