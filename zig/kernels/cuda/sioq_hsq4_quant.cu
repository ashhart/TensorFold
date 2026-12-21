// SiOQ v0.9.8 BF16/FP16/FP32 FWHT-128 INT8 quantizer, output cast, and scale broadcast kernels.
#include "sioq_hsq4_common.cuh"

extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_bf16_fwht_quant_i8(
    const uint16_t* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale,
    uint32_t M, uint32_t K, uint32_t x_stride, uint32_t flags) {
    using namespace tf_sioq_hsq4;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rot = (flags & 1u) != 0u;
    const bool blk128 = (flags & 2u) != 0u;
    const bool is_f16 = (flags & 4u) != 0u;

    const uint16_t* x_row = x_in + static_cast<size_t>(row) * x_stride;
    int8_t* q_row = act_i8 + static_cast<size_t>(row) * K;

    if (blk128) {
        float* s_row = act_scale + static_cast<size_t>(row) * nb;
        for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
            const uint32_t off = (kb << 7u) + (lane << 2u);
            float4 v = load_x4(x_row, off, is_f16);
            if (use_rot) {
                const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
                v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
                fwht128_exact_warp4(v, lane);
            }
            const bool nf = __any_sync(0xFFFFFFFFu, !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w));
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            const float sc = (nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
            const float inv_sc = 1.0f / sc;
            if (lane == 0u) s_row[kb] = sc;
            *reinterpret_cast<char4*>(q_row + off) = make_char4(
                clamp_i8_rn(v.x * inv_sc),
                clamp_i8_rn(v.y * inv_sc),
                clamp_i8_rn(v.z * inv_sc),
                clamp_i8_rn(v.w * inv_sc));
        }
        return;
    }

    float row_amax = 0.0f;
    bool nf = false;
    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x4(x_row, off, is_f16);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) nf = true;
        row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, m));
    if (__any_sync(0xFFFFFFFFu, nf)) row_amax = NAN;
    __shared__ float sm_amax[4];
    if (lane == 0u) sm_amax[warp_id] = row_amax;
    __syncthreads();
    const bool row_nf = !isfinite(sm_amax[0]) || !isfinite(sm_amax[1]) || !isfinite(sm_amax[2]) || !isfinite(sm_amax[3]);
    const float amax = fmaxf(fmaxf(sm_amax[0], sm_amax[1]), fmaxf(sm_amax[2], sm_amax[3]));
    const float sc = (row_nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0u) act_scale[row] = sc;

    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x4(x_row, off, is_f16);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_i8_rn(v.x * inv_sc),
            clamp_i8_rn(v.y * inv_sc),
            clamp_i8_rn(v.z * inv_sc),
            clamp_i8_rn(v.w * inv_sc));
    }
}

// Convert FP32 GEMM output [M, N] -> strided BF16/FP16 [M, y_stride] (or strided FP32 if out_dtype == 2).
__global__ void __launch_bounds__(256) tf_sioq_f32_to_out(
    const float* __restrict__ src,
    void* __restrict__ dst,
    uint32_t M, uint32_t N, uint32_t y_stride, uint32_t out_dtype) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= N || r >= M) return;
    const float v = src[static_cast<size_t>(r) * N + c];
    const size_t di = static_cast<size_t>(r) * y_stride + c;
    if (out_dtype == 2u) {
        reinterpret_cast<float*>(dst)[di] = v;
    } else if (out_dtype == 1u) {
        reinterpret_cast<uint16_t*>(dst)[di] = tf_sioq_hsq4::f32_to_f16_bits(v);
    } else {
        reinterpret_cast<uint16_t*>(dst)[di] = tf_sioq_hsq4::f32_to_bf16_bits(v);
    }
}


__global__ void __launch_bounds__(256) tf_sioq_bcast_row_scales(
    const float* __restrict__ row_scales,
    float* __restrict__ blk_scales,
    uint32_t M, uint32_t nb) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = M * nb;
    if (idx >= total) return;
    blk_scales[idx] = row_scales[idx / nb];
}

// FP32 activation optional SplitMix64 sign + exact FWHT-128 + symmetric INT8 quantization.
__global__ void __launch_bounds__(128) tf_sioq_f32_fwht_quant_i8(
    const float* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale,
    uint32_t M, uint32_t K, uint32_t x_stride, uint32_t flags) {
    using namespace tf_sioq_hsq4;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rot = (flags & 1u) != 0u;
    const bool blk128 = (flags & 2u) != 0u;

    const float* x_row = x_in + static_cast<size_t>(row) * x_stride;
    int8_t* q_row = act_i8 + static_cast<size_t>(row) * K;

    if (blk128) {
        float* s_row = act_scale + static_cast<size_t>(row) * nb;
        for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
            const uint32_t off = (kb << 7u) + (lane << 2u);
            float4 v = *reinterpret_cast<const float4*>(x_row + off);
            if (use_rot) {
                const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
                v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
                fwht128_exact_warp4(v, lane);
            }
            const bool nf = __any_sync(0xFFFFFFFFu, !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w));
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            const float sc = (nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
            const float inv_sc = 1.0f / sc;
            if (lane == 0u) s_row[kb] = sc;
            *reinterpret_cast<char4*>(q_row + off) = make_char4(
                clamp_i8_rn(v.x * inv_sc),
                clamp_i8_rn(v.y * inv_sc),
                clamp_i8_rn(v.z * inv_sc),
                clamp_i8_rn(v.w * inv_sc));
        }
        return;
    }

    float row_amax = 0.0f;
    bool nf = false;
    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<const float4*>(x_row + off);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) nf = true;
        row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, m));
    if (__any_sync(0xFFFFFFFFu, nf)) row_amax = NAN;
    __shared__ float sm_amax[4];
    if (lane == 0u) sm_amax[warp_id] = row_amax;
    __syncthreads();
    const bool row_nf = !isfinite(sm_amax[0]) || !isfinite(sm_amax[1]) || !isfinite(sm_amax[2]) || !isfinite(sm_amax[3]);
    const float amax = fmaxf(fmaxf(sm_amax[0], sm_amax[1]), fmaxf(sm_amax[2], sm_amax[3]));
    const float sc = (row_nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0u) act_scale[row] = sc;

    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<const float4*>(x_row + off);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_i8_rn(v.x * inv_sc),
            clamp_i8_rn(v.y * inv_sc),
            clamp_i8_rn(v.z * inv_sc),
            clamp_i8_rn(v.w * inv_sc));
    }
}

// Fused routed MoE gate_up + SwiGLU for stacked 3D HSQ4_GAUSS_G16 BLK128 banks.

} // extern "C"
