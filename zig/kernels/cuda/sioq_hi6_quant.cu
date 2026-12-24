// SiOQ v0.9.8 fused RMSNorm + signed FWHT-128/wide + symmetric INT8 quantization kernels.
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
    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        const float4 xv = *reinterpret_cast<const float4*>(x_row + off);
        ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);

    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[warp] = ss;
    __syncthreads();
    const float total_ss = (sm_ss[0] + sm_ss[1]) + (sm_ss[2] + sm_ss[3]);
    const float inv_rms = 1.0f / sqrtf(total_ss / (float)K + eps);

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
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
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
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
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
    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 16));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 8));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 4));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 2));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));

    __shared__ float sm_max[4];
    if (lane == 0u) sm_max[warp] = lmax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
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

// Generalized Signed FWHT-{128..4096} + Per-128-Block Symmetric INT8 Quant (act_mode=3 blk128).
__global__ void __launch_bounds__(128) tf_sioq_fwht_wide_quant_i8_blk128(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M, uint32_t ldx, uint32_t out_k,
    uint32_t rot_width, uint32_t blk_lo, uint32_t valid_lo, uint32_t valid_hi,
    uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t rw = (rot_width > 128u) ? rot_width : 128u;
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t c0 = blk * rw;
    if (row >= M || rw > 4096u || (rw & (rw - 1u)) != 0u || c0 + rw > out_k) return;

    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * (size_t)ldx * (x_is_f32 ? 4u : 2u);

    __shared__ float tg[4096];
    __shared__ float sm_max[4];

    for (uint32_t i = tid; i < rw; i += 128u) {
        const uint32_t gc = blk_lo + c0 + i;
        float v = 0.0f;
        if (gc >= valid_lo && gc < valid_hi) {
            const uint32_t loc = gc - valid_lo;
            v = x_is_f32
                ? reinterpret_cast<const float*>(x_row)[loc]
                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_row)[loc]);
        }
        if (use_rs) v *= rot_signs[gc];
        tg[i] = v;
    }
    __syncthreads();

    if (use_fwht) {
        const uint32_t half_w = rw >> 1u;
        for (uint32_t len = 1u; len < rw; len <<= 1u) {
            const uint32_t mask = len - 1u;
            for (uint32_t p = tid; p < half_w; p += 128u) {
                const uint32_t g = p / len;
                const uint32_t o = p & mask;
                const uint32_t i0 = (g * (len << 1u)) + o;
                const uint32_t i1 = i0 + len;
                const float x0 = tg[i0];
                const float x1 = tg[i1];
                tg[i0] = x0 + x1;
                tg[i1] = x0 - x1;
            }
            __syncthreads();
        }
    }

    const float inv_sq = !use_fwht ? 1.0f : ((rw == 128u) ? 0.088388347648318443f : (1.0f / sqrtf((float)rw)));
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb_out = out_k >> 7u;
    const uint32_t n_sb = rw >> 7u;
    int8_t* q_row = act_i8 + (size_t)row * (size_t)out_k + c0;
    float* s_row = act_scales_blk128 + (size_t)row * (size_t)nb_out + (c0 >> 7u);

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        const float v = tg[(sb << 7u) + tid] * inv_sq;
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (lane == 0u) sm_max[warp] = amax;
        __syncthreads();
        const float bmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float sc = (bmax > 1e-12f) ? (bmax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (tid == 0u) s_row[sb] = sc;
        q_row[(sb << 7u) + tid] = clamp_rint_i8(v * inv_sc);
        __syncthreads();
    }
}

// Generalized Signed FWHT-{128..4096} + Per-Row Symmetric INT8 Quant (act_mode=2 i8_rot).
__global__ void __launch_bounds__(128) tf_sioq_fwht_wide_quant_i8_row(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_row,
    uint32_t M, uint32_t ldx, uint32_t out_k,
    uint32_t rot_width, uint32_t blk_lo, uint32_t valid_lo, uint32_t valid_hi,
    uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t rw = (rot_width > 128u) ? rot_width : 128u;
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= M || rw > 4096u || (rw & (rw - 1u)) != 0u || out_k == 0u || (out_k % rw) != 0u) return;

    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const float inv_sq = !use_fwht ? 1.0f : ((rw == 128u) ? 0.088388347648318443f : (1.0f / sqrtf((float)rw)));
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * (size_t)ldx * (x_is_f32 ? 4u : 2u);
    int8_t* q_row = act_i8 + (size_t)row * (size_t)out_k;
    const uint32_t half_w = rw >> 1u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float tg[4096];
    __shared__ float sm_max[4];

    float rmax = 0.0f;
    for (uint32_t c0 = 0u; c0 < out_k; c0 += rw) {
        for (uint32_t i = tid; i < rw; i += 128u) {
            const uint32_t gc = blk_lo + c0 + i;
            float v = 0.0f;
            if (gc >= valid_lo && gc < valid_hi) {
                const uint32_t loc = gc - valid_lo;
                v = x_is_f32
                    ? reinterpret_cast<const float*>(x_row)[loc]
                    : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_row)[loc]);
            }
            if (use_rs) v *= rot_signs[gc];
            tg[i] = v;
        }
        __syncthreads();
        if (use_fwht) {
            for (uint32_t len = 1u; len < rw; len <<= 1u) {
                const uint32_t mask = len - 1u;
                for (uint32_t p = tid; p < half_w; p += 128u) {
                    const uint32_t g = p / len;
                    const uint32_t o = p & mask;
                    const uint32_t i0 = (g * (len << 1u)) + o;
                    const uint32_t i1 = i0 + len;
                    const float x0 = tg[i0];
                    const float x1 = tg[i1];
                    tg[i0] = x0 + x1;
                    tg[i1] = x0 - x1;
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < rw; i += 128u) {
            rmax = fmaxf(rmax, fabsf(tg[i] * inv_sq));
        }
        __syncthreads();
    }

    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    if (lane == 0u) sm_max[warp] = rmax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) act_scales_row[row] = sc;

    for (uint32_t c0 = 0u; c0 < out_k; c0 += rw) {
        for (uint32_t i = tid; i < rw; i += 128u) {
            const uint32_t gc = blk_lo + c0 + i;
            float v = 0.0f;
            if (gc >= valid_lo && gc < valid_hi) {
                const uint32_t loc = gc - valid_lo;
                v = x_is_f32
                    ? reinterpret_cast<const float*>(x_row)[loc]
                    : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_row)[loc]);
            }
            if (use_rs) v *= rot_signs[gc];
            tg[i] = v;
        }
        __syncthreads();
        if (use_fwht) {
            for (uint32_t len = 1u; len < rw; len <<= 1u) {
                const uint32_t mask = len - 1u;
                for (uint32_t p = tid; p < half_w; p += 128u) {
                    const uint32_t g = p / len;
                    const uint32_t o = p & mask;
                    const uint32_t i0 = (g * (len << 1u)) + o;
                    const uint32_t i1 = i0 + len;
                    const float x0 = tg[i0];
                    const float x1 = tg[i1];
                    tg[i0] = x0 + x1;
                    tg[i1] = x0 - x1;
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < rw; i += 128u) {
            q_row[c0 + i] = clamp_rint_i8((tg[i] * inv_sq) * inv_sc);
        }
        __syncthreads();
    }
}

} // extern "C"
