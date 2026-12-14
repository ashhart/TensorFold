// Flash Next's dense hyper-connection normalize and mix, included in place by flashnext_hc.cu (one image).
#pragma once

#include "common/rht4_epi.cuh"

// Dense HC uses the same stored stream sums and FP32 gamma before one BF16 normalization rounding.
extern "C" __global__ void fn_hc_normalize(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                            __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv;
    const int r = blockIdx.x, stream = blockIdx.y, nc = D / 256;
    if (threadIdx.x == 0) {
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int col = stream * D + d;
        const long long at = static_cast<long long>(r) * SS * D + col;
        OUT[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(H[at]), rinv), SCALE[col]));
    }
}

// fn_hc_normalize a block a (row, stream, 256-column slice): each block sums the stream the same way, so the same bits.
extern "C" __global__ void __launch_bounds__(256) fn_hc_normalize_cols(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                                                       __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv;
    const int r = blockIdx.x, stream = blockIdx.y, nc = D / 256;
    if (threadIdx.x == 0) {
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    const int d = blockIdx.z * 256 + threadIdx.x;
    const int col = stream * D + d;
    const long long at = static_cast<long long>(r) * SS * D + col;
    OUT[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(H[at]), rinv), SCALE[col]));
}

// Dense up-projection values are already BF16: sigmoid, product and stream mean keep their original rounding seams.
extern "C" __global__ void fn_hc_dense_mix(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                            __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    __shared__ float row[32];
    const int r = blockIdx.x, group = blockIdx.y, d = group * 32 + threadIdx.x;
    float total = 0.0f;
    for (int stream = 0; stream < SS; ++stream) {
        const long long at = (static_cast<long long>(r) * SS + stream) * D + d;
        const float value = rbf(__fmul_rn(bsig(bf(UP[at])), bf(NORMED[at])));
        total = __fadd_rn(total, value);
    }
    const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
    MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
    row[threadIdx.x] = mixed;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, row[i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

// fn_hc_dense_mix, a warp a 32-column group and eight a block: the same ops, lane 0 summing its group in order.
extern "C" __global__ void __launch_bounds__(256) fn_hc_dense_mix8(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                                                   __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    __shared__ float row[8][32];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = blockIdx.y * 8 + warp, d = group * 32 + lane;
    if (group >= D / 32) return;
    float total = 0.0f;
    for (int stream = 0; stream < SS; ++stream) {
        const long long at = (static_cast<long long>(r) * SS + stream) * D + d;
        const float value = rbf(__fmul_rn(bsig(bf(UP[at])), bf(NORMED[at])));
        total = __fadd_rn(total, value);
    }
    const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
    MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
    row[warp][lane] = mixed;
    __syncwarp();
    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, row[warp][i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

// Vectorized 128-bit coalesced fn_hc_dense_mix8 (D % 512 == 0, SS == 4): 64 threads x 8 cols = 512 cols/block,
// 8x ILP on bsig/mul, exact * 0.25f == / 4.0f, exact 32-col ascending XSM order -> bit-identical to fn_hc_dense_mix8.
extern "C" __global__ void __launch_bounds__(64) fn_hc_dense_mix_vec(const __nv_bfloat16* __restrict__ UP,
                                                                     const __nv_bfloat16* __restrict__ NORMED,
                                                                     __nv_bfloat16* __restrict__ MIXED,
                                                                     float* __restrict__ XSM, int D, int SS) {
    __shared__ float ms[16][32];
    const int r = blockIdx.x, tid = threadIdx.x;
    const int d0 = blockIdx.y * 512 + tid * 8;
    const long long base = static_cast<long long>(r) * SS * D + d0;
    float m[8];
    if (SS == 4) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(UP + base);
        const uint4 u1 = *reinterpret_cast<const uint4*>(UP + base + D);
        const uint4 u2 = *reinterpret_cast<const uint4*>(UP + base + 2 * D);
        const uint4 u3 = *reinterpret_cast<const uint4*>(UP + base + 3 * D);
        const uint4 n0 = *reinterpret_cast<const uint4*>(NORMED + base);
        const uint4 n1 = *reinterpret_cast<const uint4*>(NORMED + base + D);
        const uint4 n2 = *reinterpret_cast<const uint4*>(NORMED + base + 2 * D);
        const uint4 n3 = *reinterpret_cast<const uint4*>(NORMED + base + 3 * D);
        const __nv_bfloat16* up[4] = {
            reinterpret_cast<const __nv_bfloat16*>(&u0), reinterpret_cast<const __nv_bfloat16*>(&u1),
            reinterpret_cast<const __nv_bfloat16*>(&u2), reinterpret_cast<const __nv_bfloat16*>(&u3),
        };
        const __nv_bfloat16* nm[4] = {
            reinterpret_cast<const __nv_bfloat16*>(&n0), reinterpret_cast<const __nv_bfloat16*>(&n1),
            reinterpret_cast<const __nv_bfloat16*>(&n2), reinterpret_cast<const __nv_bfloat16*>(&n3),
        };
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float total = 0.0f;
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[0][e])), bf(nm[0][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[1][e])), bf(nm[1][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[2][e])), bf(nm[2][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[3][e])), bf(nm[3][e]))));
            m[e] = rbf(__fmul_rn(total, 0.25f));
        }
    } else {
        float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < SS; ++s) {
            const uint4 uv = *reinterpret_cast<const uint4*>(UP + base + static_cast<long long>(s) * D);
            const uint4 nv = *reinterpret_cast<const uint4*>(NORMED + base + static_cast<long long>(s) * D);
            const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
            const __nv_bfloat16* nm = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = __fadd_rn(tot[e], rbf(__fmul_rn(bsig(bf(up[e])), bf(nm[e]))));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) m[e] = rbf(__fdiv_rn(tot[e], static_cast<float>(SS)));
    }
    const uint4 out = make_uint4(pack(m[0], m[1]), pack(m[2], m[3]), pack(m[4], m[5]), pack(m[6], m[7]));
    *reinterpret_cast<uint4*>(MIXED + static_cast<long long>(r) * D + d0) = out;
    const int grp = tid >> 2, sub = tid & 3;
#pragma unroll
    for (int e = 0; e < 8; ++e) ms[grp][sub * 8 + e] = m[e];
    __syncwarp();
    if (sub == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, ms[grp][i]);
        XSM[static_cast<long long>(r) * (D / 32) + blockIdx.y * 16 + grp] = sum;
    }
}

// V16.5 opt-in dual-emit fn_hc_dense_mix_vec (`TF_THOR_V165_DECODE_PREQUANT=1`): writes bit-exact BF16 MIXED + FP32 XSM
// AND prequantizes directly into thor_lane PrequantPool (QMODE: 1=rht4_nvfp4, 2=plain_nvfp4, 3=mxfp8).
// Grid: (rp_m, D / 512, 1) where rp_m = (M + 127) & ~127; rows >= M write only 128x4 SF padding (0 DRAM reads).
template <int QMODE>
__device__ __forceinline__ void hc_dense_mix_vec_q(const __nv_bfloat16* __restrict__ UP,
                                                   const __nv_bfloat16* __restrict__ NORMED,
                                                   __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                   uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                                   float act_gs, int M, int D, int SS) {
    const int r = blockIdx.x, tid = threadIdx.x;
    if (r >= M) {
        if constexpr (QMODE == 1 || QMODE == 2) {
            if ((tid & 7) == 0) {
                const int kp16_pad4 = ((D >> 4) + 3) & ~3;
                const int blk64 = blockIdx.y * 8 + (tid >> 3);
                *reinterpret_cast<uint32_t*>(OUT_SF + rht4_epi::sf_swizzle_128x4(r, blk64 << 2, kp16_pad4)) = 0u;
            }
        } else if constexpr (QMODE == 3) {
            if ((tid & 15) == 0) {
                const int kp32_pad4 = ((D >> 5) + 3) & ~3;
                const int blk32 = blockIdx.y * 16 + (tid >> 2);
                *reinterpret_cast<uint32_t*>(OUT_SF + rht4_epi::sf_swizzle_128x4(r, blk32, kp32_pad4)) = 0x7F7F7F7Fu;
            }
        }
        return;
    }
    __shared__ float ms[16][32];
    const int d0 = blockIdx.y * 512 + tid * 8;
    const long long base = static_cast<long long>(r) * SS * D + d0;
    float m[8];
    if (SS == 4) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(UP + base);
        const uint4 u1 = *reinterpret_cast<const uint4*>(UP + base + D);
        const uint4 u2 = *reinterpret_cast<const uint4*>(UP + base + 2 * D);
        const uint4 u3 = *reinterpret_cast<const uint4*>(UP + base + 3 * D);
        const uint4 n0 = *reinterpret_cast<const uint4*>(NORMED + base);
        const uint4 n1 = *reinterpret_cast<const uint4*>(NORMED + base + D);
        const uint4 n2 = *reinterpret_cast<const uint4*>(NORMED + base + 2 * D);
        const uint4 n3 = *reinterpret_cast<const uint4*>(NORMED + base + 3 * D);
        const __nv_bfloat16* up[4] = {
            reinterpret_cast<const __nv_bfloat16*>(&u0), reinterpret_cast<const __nv_bfloat16*>(&u1),
            reinterpret_cast<const __nv_bfloat16*>(&u2), reinterpret_cast<const __nv_bfloat16*>(&u3),
        };
        const __nv_bfloat16* nm[4] = {
            reinterpret_cast<const __nv_bfloat16*>(&n0), reinterpret_cast<const __nv_bfloat16*>(&n1),
            reinterpret_cast<const __nv_bfloat16*>(&n2), reinterpret_cast<const __nv_bfloat16*>(&n3),
        };
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float total = 0.0f;
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[0][e])), bf(nm[0][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[1][e])), bf(nm[1][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[2][e])), bf(nm[2][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[3][e])), bf(nm[3][e]))));
            m[e] = rbf(__fmul_rn(total, 0.25f));
        }
    } else {
        float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < SS; ++s) {
            const uint4 uv = *reinterpret_cast<const uint4*>(UP + base + static_cast<long long>(s) * D);
            const uint4 nv = *reinterpret_cast<const uint4*>(NORMED + base + static_cast<long long>(s) * D);
            const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
            const __nv_bfloat16* nm = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = __fadd_rn(tot[e], rbf(__fmul_rn(bsig(bf(up[e])), bf(nm[e]))));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) m[e] = rbf(__fdiv_rn(tot[e], static_cast<float>(SS)));
    }
    const uint4 out = make_uint4(pack(m[0], m[1]), pack(m[2], m[3]), pack(m[4], m[5]), pack(m[6], m[7]));
    *reinterpret_cast<uint4*>(MIXED + static_cast<long long>(r) * D + d0) = out;
    const int grp = tid >> 2, sub = tid & 3;
#pragma unroll
    for (int e = 0; e < 8; ++e) ms[grp][sub * 8 + e] = m[e];
    __syncwarp();
    if (sub == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, ms[grp][i]);
        XSM[static_cast<long long>(r) * (D / 32) + blockIdx.y * 16 + grp] = sum;
    }
    if constexpr (QMODE == 1) {
        const int kp16_pad4 = ((D >> 4) + 3) & ~3;
        rht4_epi::quant_block64_rht4_nvfp4_bf16x8_emit(
            out, r, blockIdx.y * 8 + (tid >> 3), tid & 7, act_gs, OUT_Q, OUT_SF, D, kp16_pad4, true, 0xffffffffu);
    } else if constexpr (QMODE == 2) {
        const int kp16_pad4 = ((D >> 4) + 3) & ~3;
        rht4_epi::quant_block64_plain_nvfp4_bf16x8_emit(
            out, r, blockIdx.y * 8 + (tid >> 3), tid & 7, act_gs, OUT_Q, OUT_SF, D, kp16_pad4, true, 0xffffffffu);
    } else if constexpr (QMODE == 3) {
        const int kp32_pad4 = ((D >> 5) + 3) & ~3;
        rht4_epi::quant_block32_mxfp8_4lane_bf16x8_emit(
            out, r, blockIdx.y * 16 + (tid >> 2), tid & 3, OUT_Q, OUT_SF, D, kp32_pad4, true, 0xffffffffu);
    }
}

extern "C" __global__ void __launch_bounds__(64) fn_hc_dense_mix_vec_rht4(
    const __nv_bfloat16* __restrict__ UP, const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED,
    float* __restrict__ XSM, uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, float act_gs, int M, int D,
    int SS) {
    hc_dense_mix_vec_q<1>(UP, NORMED, MIXED, XSM, OUT_Q, OUT_SF, act_gs, M, D, SS);
}

extern "C" __global__ void __launch_bounds__(64) fn_hc_dense_mix_vec_fp4(
    const __nv_bfloat16* __restrict__ UP, const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED,
    float* __restrict__ XSM, uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, float act_gs, int M, int D,
    int SS) {
    hc_dense_mix_vec_q<2>(UP, NORMED, MIXED, XSM, OUT_Q, OUT_SF, act_gs, M, D, SS);
}

extern "C" __global__ void __launch_bounds__(64) fn_hc_dense_mix_vec_mx8(
    const __nv_bfloat16* __restrict__ UP, const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED,
    float* __restrict__ XSM, uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, float act_gs, int M, int D,
    int SS) {
    hc_dense_mix_vec_q<3>(UP, NORMED, MIXED, XSM, OUT_Q, OUT_SF, act_gs, M, D, SS);
}

// Exact bit-identical warp reduction for a 256-col slice when 32 lanes each hold 8 consecutive bf16^2 values.
__device__ __forceinline__ float fn_hc_slice_sum_vec8(const float (&ss)[8]) {
    constexpr unsigned FULL = 0xffffffffu;
    float u[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float t = __fadd_rn(ss[e], __shfl_xor_sync(FULL, ss[e], 2));
        u[e] = __fadd_rn(t, __shfl_xor_sync(FULL, t, 1));
    }
    const float v0 = __fadd_rn(u[0], u[4]);
    const float v1 = __fadd_rn(u[1], u[5]);
    const float v2 = __fadd_rn(u[2], u[6]);
    const float v3 = __fadd_rn(u[3], u[7]);
    const float wsum = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total = __fadd_rn(total, __shfl_sync(FULL, wsum, 4 * w));
    return total;
}

// 2048-col (NC=8, S=4) 128-bit vectorized fused writeback+normalize with load-before-store, optional V_Y16 bf16
// routed slots, direct shared expert fp32 rows (no scatter), and zero-slice skip. Bit-identical to scalar hc_wbn_d8.
template <int MODE, bool Y16>
__device__ __forceinline__ void hc_wbn_d8_lean(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                               const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                               const float* __restrict__ Y, const float* __restrict__ WTS,
                                               const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                                               long long RS, float eps, int TOPK, int SLOTS, int WORLD, int ZERO) {
    constexpr int NC = 8, S = 4, D = NC * 256;
    __shared__ float slice_pss[NC][S];
    __shared__ float rinv[S];
    const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d0 = c * 256 + lane * 8;
    const long long at0 = static_cast<long long>(r) * S * D + d0;
    uint4 hraw[S];
#pragma unroll
    for (int s = 0; s < S; ++s) hraw[s] = *reinterpret_cast<const uint4*>(H + at0 + static_cast<long long>(s) * D);
    float br[8];
    if constexpr (MODE == 4) {
        const float4 a0 = *reinterpret_cast<const float4*>(BR + static_cast<long long>(r) * D + d0);
        const float4 a1 = *reinterpret_cast<const float4*>(BR + static_cast<long long>(r) * D + d0 + 4);
        br[0] = a0.x; br[1] = a0.y; br[2] = a0.z; br[3] = a0.w;
        br[4] = a1.x; br[5] = a1.y; br[6] = a1.z; br[7] = a1.w;
        for (int k = 1; k < WORLD - ZERO; ++k) {
            const float4 b0 = *reinterpret_cast<const float4*>(BR + k * RS + static_cast<long long>(r) * D + d0);
            const float4 b1 = *reinterpret_cast<const float4*>(BR + k * RS + static_cast<long long>(r) * D + d0 + 4);
            br[0] = __fadd_rn(br[0], b0.x); br[1] = __fadd_rn(br[1], b0.y);
            br[2] = __fadd_rn(br[2], b0.z); br[3] = __fadd_rn(br[3], b0.w);
            br[4] = __fadd_rn(br[4], b1.x); br[5] = __fadd_rn(br[5], b1.y);
            br[6] = __fadd_rn(br[6], b1.z); br[7] = __fadd_rn(br[7], b1.w);
        }
        if (ZERO) {
#pragma unroll
            for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) br[e] = 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            const float wt = __ldg(WTS + at);
            if constexpr (Y16) {
                const uint4 yv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
                const __nv_bfloat16* yp = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
                for (int e = 0; e < 8; ++e) br[e] = __fmaf_rn(bf(yp[e]), wt, br[e]);
            } else {
                const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
                const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
                br[0] = __fmaf_rn(y0.x, wt, br[0]); br[1] = __fmaf_rn(y0.y, wt, br[1]);
                br[2] = __fmaf_rn(y0.z, wt, br[2]); br[3] = __fmaf_rn(y0.w, wt, br[3]);
                br[4] = __fmaf_rn(y1.x, wt, br[4]); br[5] = __fmaf_rn(y1.y, wt, br[5]);
                br[6] = __fmaf_rn(y1.z, wt, br[6]); br[7] = __fmaf_rn(y1.w, wt, br[7]);
            }
        }
        const long long at = static_cast<long long>(r) * SLOTS + TOPK;
        const float wt = __ldg(WTS + at);
        const float* sh_src = BR != nullptr ? (BR + static_cast<long long>(r) * D + d0) : (Y + at * D + d0);
        const float4 s0 = *reinterpret_cast<const float4*>(sh_src);
        const float4 s1 = *reinterpret_cast<const float4*>(sh_src + 4);
        br[0] = __fmaf_rn(s0.x, wt, br[0]); br[1] = __fmaf_rn(s0.y, wt, br[1]);
        br[2] = __fmaf_rn(s0.z, wt, br[2]); br[3] = __fmaf_rn(s0.w, wt, br[3]);
        br[4] = __fmaf_rn(s1.x, wt, br[4]); br[5] = __fmaf_rn(s1.y, wt, br[5]);
        br[6] = __fmaf_rn(s1.z, wt, br[6]); br[7] = __fmaf_rn(s1.w, wt, br[7]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
    uint4 hout[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float iv = bf(__ldg(INJ + r * S + s));
        const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hraw[s]);
        float hv[8], ss[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            hv[e] = rbf(__fmaf_rn(br[e], iv, bf(hp[e])));
            ss[e] = __fmul_rn(hv[e], hv[e]);
        }
        hout[s] = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
        *reinterpret_cast<uint4*>(HOUT + at0 + static_cast<long long>(s) * D) = hout[s];
        const float total = fn_hc_slice_sum_vec8(ss);
        if (lane == 0) {
            slice_pss[c][s] = total;
            PSS[(static_cast<long long>(r) * NC + c) * S + s] = total;
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
#pragma unroll
        for (int cc = 0; cc < NC; ++cc) all = __fadd_rn(all, slice_pss[cc][threadIdx.x]);
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float rv = rinv[s];
        const int col = s * D + d0;
        const float4 sc0 = *reinterpret_cast<const float4*>(SCALE + col);
        const float4 sc1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
        const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hout[s]);
        const uint4 out = make_uint4(
            pack(__fmul_rn(__fmul_rn(bf(hp[0]), rv), sc0.x), __fmul_rn(__fmul_rn(bf(hp[1]), rv), sc0.y)),
            pack(__fmul_rn(__fmul_rn(bf(hp[2]), rv), sc0.z), __fmul_rn(__fmul_rn(bf(hp[3]), rv), sc0.w)),
            pack(__fmul_rn(__fmul_rn(bf(hp[4]), rv), sc1.x), __fmul_rn(__fmul_rn(bf(hp[5]), rv), sc1.y)),
            pack(__fmul_rn(__fmul_rn(bf(hp[6]), rv), sc1.z), __fmul_rn(__fmul_rn(bf(hp[7]), rv), sc1.w)));
        *reinterpret_cast<uint4*>(NORM + static_cast<long long>(r) * S * D + col) = out;
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe_d8_lean(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ, const float* Y,
    const float* WTS, const float* SH, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_wbn_d8_lean<2, false>(H, HOUT, PSS, SH, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe16_d8(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ, const float* Y,
    const float* WTS, const float* SH, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_wbn_d8_lean<2, true>(H, HOUT, PSS, SH, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_slices_d8_lean(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR, const __nv_bfloat16* INJ, long long RS,
    const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD, int ZERO) {
    hc_wbn_d8_lean<4, false>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, ZERO);
}

// V16.5 opt-in dual-emit hc_wbn_d8_lean (`TF_THOR_V165_DECODE_PREQUANT=1`): writes bit-exact HOUT, PSS, and BF16 NORM
// (required by fn_hc_dense_mix_vec) AND prequantizes NORM [M, 8192] straight into thor_lane PrequantPool for hc_down
// (QMODE: 1=rht4_nvfp4, 2=plain_nvfp4, 3=mxfp8; MODE: 0=no-branch, 2=MoE, 4=slices). Grid: (rp_m, 1, 1), Block: 256.
template <int MODE, bool Y16, int QMODE>
__device__ __forceinline__ void hc_wbn_d8_lean_q(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                                 const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                                 const float* __restrict__ Y, const float* __restrict__ WTS,
                                                 const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                                                 uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                                 float act_gs, int M, long long RS, float eps, int TOPK, int SLOTS,
                                                 int WORLD, int ZERO) {
    constexpr int NC = 8, S = 4, D = NC * 256;
    const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (r >= M) {
        if constexpr (QMODE == 1 || QMODE == 2) {
            if ((lane & 7) == 0) {
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const int blk64 = s * 32 + c * 4 + (lane >> 3);
                    *reinterpret_cast<uint32_t*>(OUT_SF + rht4_epi::sf_swizzle_128x4(r, blk64 << 2, 512)) = 0u;
                }
            }
        } else if constexpr (QMODE == 3) {
            if ((lane & 15) == 0) {
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const int blk32 = s * 64 + c * 8 + (lane >> 2);
                    *reinterpret_cast<uint32_t*>(OUT_SF + rht4_epi::sf_swizzle_128x4(r, blk32, 256)) = 0x7F7F7F7Fu;
                }
            }
        }
        return;
    }
    __shared__ float slice_pss[NC][S];
    __shared__ float rinv[S];
    const int d0 = c * 256 + lane * 8;
    const long long at0 = static_cast<long long>(r) * S * D + d0;
    uint4 hraw[S];
#pragma unroll
    for (int s = 0; s < S; ++s) hraw[s] = *reinterpret_cast<const uint4*>(H + at0 + static_cast<long long>(s) * D);
    uint4 hout[S];
    if constexpr (MODE == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            hout[s] = hraw[s];
            const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hraw[s]);
            float ss[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float hv = bf(hp[e]);
                ss[e] = __fmul_rn(hv, hv);
            }
            const float total = fn_hc_slice_sum_vec8(ss);
            if (lane == 0) {
                slice_pss[c][s] = total;
                PSS[(static_cast<long long>(r) * NC + c) * S + s] = total;
            }
        }
    } else {
        float br[8];
        if constexpr (MODE == 4) {
            const float4 a0 = *reinterpret_cast<const float4*>(BR + static_cast<long long>(r) * D + d0);
            const float4 a1 = *reinterpret_cast<const float4*>(BR + static_cast<long long>(r) * D + d0 + 4);
            br[0] = a0.x; br[1] = a0.y; br[2] = a0.z; br[3] = a0.w;
            br[4] = a1.x; br[5] = a1.y; br[6] = a1.z; br[7] = a1.w;
            for (int k = 1; k < WORLD - ZERO; ++k) {
                const float4 b0 = *reinterpret_cast<const float4*>(BR + k * RS + static_cast<long long>(r) * D + d0);
                const float4 b1 = *reinterpret_cast<const float4*>(BR + k * RS + static_cast<long long>(r) * D + d0 + 4);
                br[0] = __fadd_rn(br[0], b0.x); br[1] = __fadd_rn(br[1], b0.y);
                br[2] = __fadd_rn(br[2], b0.z); br[3] = __fadd_rn(br[3], b0.w);
                br[4] = __fadd_rn(br[4], b1.x); br[5] = __fadd_rn(br[5], b1.y);
                br[6] = __fadd_rn(br[6], b1.z); br[7] = __fadd_rn(br[7], b1.w);
            }
            if (ZERO) {
#pragma unroll
                for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) br[e] = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                const long long at = static_cast<long long>(r) * SLOTS + k;
                const float wt = __ldg(WTS + at);
                if constexpr (Y16) {
                    const uint4 yv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
                    const __nv_bfloat16* yp = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
                    for (int e = 0; e < 8; ++e) br[e] = __fmaf_rn(bf(yp[e]), wt, br[e]);
                } else {
                    const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
                    const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
                    br[0] = __fmaf_rn(y0.x, wt, br[0]); br[1] = __fmaf_rn(y0.y, wt, br[1]);
                    br[2] = __fmaf_rn(y0.z, wt, br[2]); br[3] = __fmaf_rn(y0.w, wt, br[3]);
                    br[4] = __fmaf_rn(y1.x, wt, br[4]); br[5] = __fmaf_rn(y1.y, wt, br[5]);
                    br[6] = __fmaf_rn(y1.z, wt, br[6]); br[7] = __fmaf_rn(y1.w, wt, br[7]);
                }
            }
            const long long at = static_cast<long long>(r) * SLOTS + TOPK;
            const float wt = __ldg(WTS + at);
            const float* sh_src = BR != nullptr ? (BR + static_cast<long long>(r) * D + d0) : (Y + at * D + d0);
            const float4 s0 = *reinterpret_cast<const float4*>(sh_src);
            const float4 s1 = *reinterpret_cast<const float4*>(sh_src + 4);
            br[0] = __fmaf_rn(s0.x, wt, br[0]); br[1] = __fmaf_rn(s0.y, wt, br[1]);
            br[2] = __fmaf_rn(s0.z, wt, br[2]); br[3] = __fmaf_rn(s0.w, wt, br[3]);
            br[4] = __fmaf_rn(s1.x, wt, br[4]); br[5] = __fmaf_rn(s1.y, wt, br[5]);
            br[6] = __fmaf_rn(s1.z, wt, br[6]); br[7] = __fmaf_rn(s1.w, wt, br[7]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float iv = bf(__ldg(INJ + r * S + s));
            const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hraw[s]);
            float hv[8], ss[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                hv[e] = rbf(__fmaf_rn(br[e], iv, bf(hp[e])));
                ss[e] = __fmul_rn(hv[e], hv[e]);
            }
            hout[s] = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
            *reinterpret_cast<uint4*>(HOUT + at0 + static_cast<long long>(s) * D) = hout[s];
            const float total = fn_hc_slice_sum_vec8(ss);
            if (lane == 0) {
                slice_pss[c][s] = total;
                PSS[(static_cast<long long>(r) * NC + c) * S + s] = total;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
#pragma unroll
        for (int cc = 0; cc < NC; ++cc) all = __fadd_rn(all, slice_pss[cc][threadIdx.x]);
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float rv = rinv[s];
        const int col = s * D + d0;
        const float4 sc0 = *reinterpret_cast<const float4*>(SCALE + col);
        const float4 sc1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
        const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hout[s]);
        const uint4 out = make_uint4(
            pack(__fmul_rn(__fmul_rn(bf(hp[0]), rv), sc0.x), __fmul_rn(__fmul_rn(bf(hp[1]), rv), sc0.y)),
            pack(__fmul_rn(__fmul_rn(bf(hp[2]), rv), sc0.z), __fmul_rn(__fmul_rn(bf(hp[3]), rv), sc0.w)),
            pack(__fmul_rn(__fmul_rn(bf(hp[4]), rv), sc1.x), __fmul_rn(__fmul_rn(bf(hp[5]), rv), sc1.y)),
            pack(__fmul_rn(__fmul_rn(bf(hp[6]), rv), sc1.z), __fmul_rn(__fmul_rn(bf(hp[7]), rv), sc1.w)));
        *reinterpret_cast<uint4*>(NORM + static_cast<long long>(r) * S * D + col) = out;
        if constexpr (QMODE == 1) {
            const int blk64 = s * 32 + c * 4 + (lane >> 3);
            rht4_epi::quant_block64_rht4_nvfp4_bf16x8_emit(
                out, r, blk64, lane & 7, act_gs, OUT_Q, OUT_SF, S * D, 512, true, 0xffffffffu);
        } else if constexpr (QMODE == 2) {
            const int blk64 = s * 32 + c * 4 + (lane >> 3);
            rht4_epi::quant_block64_plain_nvfp4_bf16x8_emit(
                out, r, blk64, lane & 7, act_gs, OUT_Q, OUT_SF, S * D, 512, true, 0xffffffffu);
        } else if constexpr (QMODE == 3) {
            const int blk32 = s * 64 + c * 8 + (lane >> 2);
            rht4_epi::quant_block32_mxfp8_4lane_bf16x8_emit(
                out, r, blk32, lane & 3, OUT_Q, OUT_SF, S * D, 256, true, 0xffffffffu);
        }
    }
}

#define TF_HC_WBN_MODE0_Q(NAME, QMODE) \
extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
    const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, \
    uint8_t* OUT_Q, uint8_t* OUT_SF, float act_gs, int M, float eps) { \
    hc_wbn_d8_lean_q<0, false, QMODE>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, \
                                      OUT_Q, OUT_SF, act_gs, M, 0, eps, 0, 1, 1, 0); \
}
TF_HC_WBN_MODE0_Q(fn_hc_writeback_norm_mode0_d8_lean_rht4, 1)
TF_HC_WBN_MODE0_Q(fn_hc_writeback_norm_mode0_d8_lean_fp4, 2)
TF_HC_WBN_MODE0_Q(fn_hc_writeback_norm_mode0_d8_lean_mx8, 3)
#undef TF_HC_WBN_MODE0_Q

#define TF_HC_WBN_MOE_Q(NAME, Y16, QMODE) \
extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ, const float* Y, \
    const float* WTS, const float* SH, const float* SCALE, __nv_bfloat16* NORM, \
    uint8_t* OUT_Q, uint8_t* OUT_SF, float act_gs, int M, float eps, int TOPK, int SLOTS) { \
    hc_wbn_d8_lean_q<2, Y16, QMODE>(H, HOUT, PSS, SH, INJ, Y, WTS, SCALE, NORM, \
                                    OUT_Q, OUT_SF, act_gs, M, 0, eps, TOPK, SLOTS, 1, 0); \
}
TF_HC_WBN_MOE_Q(fn_hc_writeback_norm_moe_d8_lean_rht4, false, 1)
TF_HC_WBN_MOE_Q(fn_hc_writeback_norm_moe_d8_lean_fp4, false, 2)
TF_HC_WBN_MOE_Q(fn_hc_writeback_norm_moe_d8_lean_mx8, false, 3)
TF_HC_WBN_MOE_Q(fn_hc_writeback_norm_moe16_d8_rht4, true, 1)
TF_HC_WBN_MOE_Q(fn_hc_writeback_norm_moe16_d8_fp4, true, 2)
TF_HC_WBN_MOE_Q(fn_hc_writeback_norm_moe16_d8_mx8, true, 3)
#undef TF_HC_WBN_MOE_Q

#define TF_HC_WBN_SLICES_Q(NAME, QMODE) \
extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR, const __nv_bfloat16* INJ, long long RS, \
    const float* SCALE, __nv_bfloat16* NORM, uint8_t* OUT_Q, uint8_t* OUT_SF, float act_gs, int M, float eps, \
    int WORLD, int ZERO) { \
    hc_wbn_d8_lean_q<4, false, QMODE>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, \
                                      OUT_Q, OUT_SF, act_gs, M, RS, eps, 0, 1, WORLD, ZERO); \
}
TF_HC_WBN_SLICES_Q(fn_hc_writeback_norm_slices_d8_lean_rht4, 1)
TF_HC_WBN_SLICES_Q(fn_hc_writeback_norm_slices_d8_lean_fp4, 2)
TF_HC_WBN_SLICES_Q(fn_hc_writeback_norm_slices_d8_lean_mx8, 3)
#undef TF_HC_WBN_SLICES_Q

extern "C" __global__ void __launch_bounds__(256) fn_hc_y16_widen_d8(float* Y, int SLOTS) {
    constexpr int D = 2048, NC = 8;
    const long long at = static_cast<long long>(blockIdx.x) * SLOTS + blockIdx.y;
    const __nv_bfloat16* y16 = reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D;
    float v[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) v[j] = bf(y16[j * 256 + threadIdx.x]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NC; ++j) Y[at * D + j * 256 + threadIdx.x] = v[j];
}
