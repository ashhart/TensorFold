// SiOQ v0.9.8 fused RMSNorm + signed FWHT-128 + symmetric INT8 quantization kernels.
#include "sioq_hi6_common.cuh"

extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_rmsnorm_fwht128_quant_i8_blk128(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,
    const float* __restrict__ rot_signs,
    float eps,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M, uint32_t K, uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_nw = (flags & 1u) != 0u;
    const bool use_rs = (flags & 2u) != 0u;
    const float* x_row = x_in + (size_t)row * K;
    int8_t* q_row = act_i8 + (size_t)row * K;
    float* s_row = act_scales_blk128 + (size_t)row * nb;

    float ss = 0.0f;
    bool row_nf = false;
    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        const float4 xv = *reinterpret_cast<const float4*>(x_row + off);
        if (!isfinite(xv.x) || !isfinite(xv.y) || !isfinite(xv.z) || !isfinite(xv.w)) row_nf = true;
        ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    if (__any_sync(0xFFFFFFFFu, row_nf)) ss = NAN;

    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[warp] = ss;
    __syncthreads();
    const float total_ss = (sm_ss[0] + sm_ss[1]) + (sm_ss[2] + sm_ss[3]);
    const float inv_rms = 1.0f / sqrtf(total_ss / (float)K + eps);
    const bool rms_nf = !isfinite(total_ss) || !isfinite(inv_rms);

    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<const float4*>(x_row + off);
        if (use_nw) {
            const float4 nw = *reinterpret_cast<const float4*>(norm_w + off);
            v.x *= nw.x; v.y *= nw.y; v.z *= nw.z; v.w *= nw.w;
        }
        v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        fwht128_exact_simd4(v, lane);
        const bool nf = __any_sync(0xFFFFFFFFu, rms_nf || !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w));
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = (nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_rint_i8(v.x * inv_sc), clamp_rint_i8(v.y * inv_sc),
            clamp_rint_i8(v.z * inv_sc), clamp_rint_i8(v.w * inv_sc));
    }
}

// Signed FWHT-128 + Symmetric INT8 Quant (act_mode=3 blk128, Grid: M, Block: 128).
__global__ void __launch_bounds__(128) tf_sioq_fwht128_quant_i8_blk128(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M, uint32_t K, uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * K * (x_is_f32 ? 4u : 2u);
    int8_t* q_row = act_i8 + (size_t)row * K;
    float* s_row = act_scales_blk128 + (size_t)row * nb;

    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        const bool nf = __any_sync(0xFFFFFFFFu, !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w));
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = (nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_rint_i8(v.x * inv_sc), clamp_rint_i8(v.y * inv_sc),
            clamp_rint_i8(v.z * inv_sc), clamp_rint_i8(v.w * inv_sc));
    }
}

// Signed FWHT-128 + Per-Row Symmetric INT8 Quant (act_mode=2 i8_rot, Grid: M, Block: 128).
__global__ void __launch_bounds__(128) tf_sioq_fwht128_quant_i8_row(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_row,
    uint32_t M, uint32_t K, uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * K * (x_is_f32 ? 4u : 2u);
    int8_t* q_row = act_i8 + (size_t)row * K;

    float lmax = 0.0f;
    bool nf = false;
    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) nf = true;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 16));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 8));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 4));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 2));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
    if (__any_sync(0xFFFFFFFFu, nf)) lmax = NAN;

    __shared__ float sm_max[4];
    if (lane == 0u) sm_max[warp] = lmax;
    __syncthreads();
    const bool row_nf = !isfinite(sm_max[0]) || !isfinite(sm_max[1]) || !isfinite(sm_max[2]) || !isfinite(sm_max[3]);
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (row_nf || !isfinite(amax)) ? NAN : ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f);
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0u) act_scales_row[row] = sc;

    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_rint_i8(v.x * inv_sc), clamp_rint_i8(v.y * inv_sc),
            clamp_rint_i8(v.z * inv_sc), clamp_rint_i8(v.w * inv_sc));
    }
}

} // extern "C"
