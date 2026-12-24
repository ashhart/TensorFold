// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/reduce.cuh"
#include "common/utq_mma.cuh"
#include "utq_common.cuh"

// Int8 weights [N,K], an F16 scale per 64 columns, FP32 sums. M <= 16 picks by (N,K), so bits do not vary with M.
namespace utq {

__device__ __forceinline__ bool gs64_aligned(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

__device__ __forceinline__ uint4 gs64_weights16(const int8_t* src, bool aligned) {
    if (aligned) return __ldg(reinterpret_cast<const uint4*>(src));
    unsigned word[4] = {};
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) word[j >> 2] |= unsigned(uint8_t(src[j])) << ((j & 3) * 8);
    return make_uint4(word[0], word[1], word[2], word[3]);
}

__device__ __forceinline__ uint4 gs64_inputs8(const __nv_bfloat16* src, bool aligned) {
    if (aligned) return __ldg(reinterpret_cast<const uint4*>(src));
    unsigned word[4] = {};
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) word[j >> 1] |= unsigned(__bfloat16_as_ushort(src[j])) << ((j & 1) * 16);
    return make_uint4(word[0], word[1], word[2], word[3]);
}

__device__ __forceinline__ float gs64_code(const uint4& packed, unsigned j) {
    const unsigned word = j < 8 ? (j < 4 ? packed.x : packed.y) : (j < 12 ? packed.z : packed.w);
    return float(int(((word >> ((j & 3) * 8)) & 255u) ^ 128u) - 128);
}

// Exact bit-level conversion of two signed int8 bytes (in low 16 bits) to packed bf16x2.
__device__ __forceinline__ uint32_t gs64_i8x2_to_bf16x2(uint32_t u16) {
    const uint32_t spread = (u16 & 0x00FFu) | ((u16 & 0xFF00u) << 8);
    const uint32_t lo = (spread & 0x007F007Fu) | 0x43004300u;
    const uint32_t hi = (spread & 0x00800080u) | 0x43004300u;
    uint32_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(lo), "r"(hi));
#elif defined(__CUDA_ARCH__)
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(out) : "r"(lo), "r"(0x3F803F80u), "r"(hi ^ 0x80008000u));
#else
    (void)lo;
    (void)hi;
    const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(float(static_cast<int8_t>(u16 & 0xFFu))));
    const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(float(static_cast<int8_t>(u16 >> 8))));
    out = uint32_t(b0) | (uint32_t(b1) << 16);
#endif
    return out;
}

// Adds 16 scaled columns using 4-way independent FP32 accumulators (hoisted per-group scale).
__device__ __forceinline__ float gs64_chunk(
    const int8_t* w, const __nv_bfloat16* x, float scale, float sum, bool w_aligned, bool x_aligned) {
    const uint4 codes = gs64_weights16(w, w_aligned);
    const uint4 in0 = gs64_inputs8(x, x_aligned);
    const uint4 in1 = gs64_inputs8(x + 8, x_aligned);
    const unsigned cw[4] = { codes.x, codes.y, codes.z, codes.w };
    const unsigned xw[8] = { in0.x, in0.y, in0.z, in0.w, in1.x, in1.y, in1.z, in1.w };
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (unsigned g = 0; g < 4; ++g) {
        const unsigned ww = cw[g];
        const unsigned x01 = xw[g * 2];
        const unsigned x23 = xw[g * 2 + 1];
        a0 = fmaf(__uint_as_float(x01 << 16), float(static_cast<int8_t>(ww & 255u)), a0);
        a1 = fmaf(__uint_as_float(x01 & 0xFFFF0000u), float(static_cast<int8_t>((ww >> 8) & 255u)), a1);
        a2 = fmaf(__uint_as_float(x23 << 16), float(static_cast<int8_t>((ww >> 16) & 255u)), a2);
        a3 = fmaf(__uint_as_float(x23 & 0xFFFF0000u), float(static_cast<int8_t>(ww >> 24)), a3);
    }
    return fmaf((a0 + a1) + (a2 + a3), scale, sum);
}

// One warp per output column (supports blockDim.x in {32, 64, 128}).
__device__ __forceinline__ void gs64_column(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y, unsigned N, unsigned K) {
    const unsigned lane = threadIdx.x & 31;
    const size_t n = size_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    const size_t m = blockIdx.y;
    const bool wa = gs64_aligned(w), xa = gs64_aligned(x);
    const int8_t* wn = w + n * K;
    const __half* sn = scales + ((n * K) >> 6);
    const __nv_bfloat16* xm = x + m * K;
    float sum = 0.0f;
    if (wa && xa && lane * 16u < K) {
        size_t k = lane * 16u;
        uint4 codes = __ldg(reinterpret_cast<const uint4*>(wn + k));
        uint4 in0 = __ldg(reinterpret_cast<const uint4*>(xm + k));
        uint4 in1 = __ldg(reinterpret_cast<const uint4*>(xm + k + 8));
        float sc = __half2float(__ldg(sn + (k >> 6)));
        for (; k + 512u < K; k += 512u) {
            const size_t nk = k + 512u;
            const uint4 ncodes = __ldg(reinterpret_cast<const uint4*>(wn + nk));
            const uint4 nin0 = __ldg(reinterpret_cast<const uint4*>(xm + nk));
            const uint4 nin1 = __ldg(reinterpret_cast<const uint4*>(xm + nk + 8));
            const float nsc = __half2float(__ldg(sn + (nk >> 6)));
            const unsigned cw[4] = { codes.x, codes.y, codes.z, codes.w };
            const unsigned xw[8] = { in0.x, in0.y, in0.z, in0.w, in1.x, in1.y, in1.z, in1.w };
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                const unsigned ww = cw[g], x01 = xw[g * 2], x23 = xw[g * 2 + 1];
                a0 = fmaf(__uint_as_float(x01 << 16), float(static_cast<int8_t>(ww & 255u)), a0);
                a1 = fmaf(__uint_as_float(x01 & 0xFFFF0000u), float(static_cast<int8_t>((ww >> 8) & 255u)), a1);
                a2 = fmaf(__uint_as_float(x23 << 16), float(static_cast<int8_t>((ww >> 16) & 255u)), a2);
                a3 = fmaf(__uint_as_float(x23 & 0xFFFF0000u), float(static_cast<int8_t>(ww >> 24)), a3);
            }
            sum = fmaf((a0 + a1) + (a2 + a3), sc, sum);
            codes = ncodes; in0 = nin0; in1 = nin1; sc = nsc;
        }
        const unsigned cw[4] = { codes.x, codes.y, codes.z, codes.w };
        const unsigned xw[8] = { in0.x, in0.y, in0.z, in0.w, in1.x, in1.y, in1.z, in1.w };
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (unsigned g = 0; g < 4; ++g) {
            const unsigned ww = cw[g], x01 = xw[g * 2], x23 = xw[g * 2 + 1];
            a0 = fmaf(__uint_as_float(x01 << 16), float(static_cast<int8_t>(ww & 255u)), a0);
            a1 = fmaf(__uint_as_float(x01 & 0xFFFF0000u), float(static_cast<int8_t>((ww >> 8) & 255u)), a1);
            a2 = fmaf(__uint_as_float(x23 << 16), float(static_cast<int8_t>((ww >> 16) & 255u)), a2);
            a3 = fmaf(__uint_as_float(x23 & 0xFFFF0000u), float(static_cast<int8_t>(ww >> 24)), a3);
        }
        sum = fmaf((a0 + a1) + (a2 + a3), sc, sum);
    } else {
        for (size_t k = lane * 16; k < K; k += 512)
            sum = gs64_chunk(wn + k, xm + k, __half2float(__ldg(sn + (k >> 6))), sum, wa, xa);
    }
    sum = tf_common::warp_sum(sum);
    if (lane == 0) y[m * N + n] = __float2bfloat16_rn(sum);
}

// Eight lanes per output column, K <= 512. Chunks add in the order of a 32-lane butterfly, so the bits match it.
__device__ __forceinline__ void gs64_short(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y, unsigned N, unsigned K) {
    const unsigned lane = threadIdx.x & 7;
    const size_t n = size_t(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const size_t m = blockIdx.y;
    const bool wa = gs64_aligned(w), xa = gs64_aligned(x);
    float part[4] = {};
    #pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        const size_t k = (c * 8 + lane) * 16;
        if (n < N && k < K)
            part[c] = gs64_chunk(w + n * K + k, x + m * K + k, __half2float(__ldg(scales + ((n * K + k) >> 6))), 0.0f, wa, xa);
    }
    float sum = (part[0] + part[2]) + (part[1] + part[3]);
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, 8);
    if (lane == 0 && n < N) y[m * N + n] = __float2bfloat16_rn(sum);
}

// One block per (output, 256-column slice): two columns a thread.
__device__ __forceinline__ void gs64_slice256(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, float* partial, unsigned M, unsigned N, unsigned K) {
    __shared__ float warps[4];
    const size_t n = blockIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const size_t k = size_t(blockIdx.z) * 256 + threadIdx.x * 2;
    const float scale = __half2float(__ldg(scales + ((n * K + k) >> 6)));
    const int8_t* codes = w + n * K + k;
    const __nv_bfloat16* in = x + m * K + k;
    float sum = __bfloat162float(in[0]) * (float(codes[0]) * scale);
    sum = fmaf(__bfloat162float(in[1]), float(codes[1]) * scale, sum);
    sum = tf_common::block_sum_serial(sum, warps);
    if (threadIdx.x == 0) partial[(size_t(blockIdx.z) * M + m) * N + n] = sum;
}

// One warp per (output, 1024-column slice).
__device__ __forceinline__ void gs64_slice1024(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, float* partial, unsigned M, unsigned N, unsigned K) {
    const unsigned lane = threadIdx.x & 31;
    const size_t n = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5), m = blockIdx.y;
    if (n >= N) return;
    const bool wa = gs64_aligned(w), xa = gs64_aligned(x);
    float sum = 0.0f;
    #pragma unroll
    for (unsigned c = 0; c < 2; ++c) {
        const size_t k = size_t(blockIdx.z) * 1024 + c * 512 + lane * 16;
        sum = gs64_chunk(w + n * K + k, x + m * K + k, __half2float(__ldg(scales + ((n * K + k) >> 6))), sum, wa, xa);
    }
    sum = tf_common::warp_sum(sum);
    if (lane == 0) partial[(size_t(blockIdx.z) * M + m) * N + n] = sum;
}

// 3-stage cp.async swizzled 64x64x64 BF16 TC tile with exact register int8->bf16x2 conversion.
__device__ __forceinline__ void gs64_tile(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y,
    unsigned M, unsigned N, unsigned K) {
    constexpr unsigned STAGES = 3u;
    alignas(16) __shared__ uint16_t s_A[STAGES][64][64];
    alignas(16) __shared__ uint8_t s_W[STAGES][64][64];
    alignas(16) __shared__ float s_S[STAGES][64];

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned g = lane >> 2, tg = lane & 3, wm = warp >> 2, wn = warp & 3;
    const int linear_b = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int2 tile = qmm_frag::tile_of(linear_b, static_cast<int>(M), static_cast<int>(N), 64, 64, 8);
    const size_t m0 = static_cast<size_t>(tile.x), n0 = static_cast<size_t>(tile.y);
    if (m0 >= M || n0 >= N) return;
    const bool wa = gs64_aligned(w), xa = gs64_aligned(x);
    const unsigned n_grp = K >> 6;

    const unsigned a_r0 = tid >> 3, a_c0 = tid & 7u;
    const unsigned a_r1 = a_r0 + 32u;
    const unsigned a_swz0 = (a_c0 ^ (a_r0 & 7u)) * 8u;
    const unsigned a_swz1 = (a_c0 ^ (a_r1 & 7u)) * 8u;
    const unsigned w_r = tid >> 2, w_c = tid & 3u;
    const unsigned w_swz = (w_c ^ ((w_r >> 1) & 3u)) * 16u;

    auto load_stage = [&](unsigned st, unsigned grp) {
        const size_t k0 = size_t(grp) * 64;
        if (xa) {
            const bool ok0 = m0 + a_r0 < M;
            qmm_frag::cp16z(&s_A[st][a_r0][a_swz0], ok0 ? (x + (m0 + a_r0) * K + k0 + a_c0 * 8u) : x, ok0);
            const bool ok1 = m0 + a_r1 < M;
            qmm_frag::cp16z(&s_A[st][a_r1][a_swz1], ok1 ? (x + (m0 + a_r1) * K + k0 + a_c0 * 8u) : x, ok1);
        } else {
            *reinterpret_cast<uint4*>(&s_A[st][a_r0][a_swz0]) =
                (m0 + a_r0 < M) ? gs64_inputs8(x + (m0 + a_r0) * K + k0 + a_c0 * 8u, false) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_A[st][a_r1][a_swz1]) =
                (m0 + a_r1 < M) ? gs64_inputs8(x + (m0 + a_r1) * K + k0 + a_c0 * 8u, false) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (wa) {
            const bool wok = n0 + w_r < N;
            qmm_frag::cp16z(&s_W[st][w_r][w_swz], wok ? (w + (n0 + w_r) * K + k0 + w_c * 16u) : w, wok);
        } else {
            *reinterpret_cast<uint4*>(&s_W[st][w_r][w_swz]) =
                (n0 + w_r < N) ? gs64_weights16(w + (n0 + w_r) * K + k0 + w_c * 16u, false) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            s_S[st][tid] = (n0 + tid < N) ? __half2float(__ldg(scales + (n0 + tid) * n_grp + grp)) : 0.0f;
        }
        if (xa || wa) qmm_frag::commit();
    };

    float tot[2][2][4] = {};
    if (n_grp > 0u) load_stage(0u, 0u);
    if (n_grp > 1u) load_stage(1u, 1u);

    const unsigned a_lr0 = wm * 32u + (lane & 15u);
    const unsigned a_lr1 = a_lr0 + 16u;
    const unsigned a_chi = (lane >> 4) & 1u;

    for (unsigned grp = 0u; grp < n_grp; ++grp) {
        const unsigned cur = grp % STAGES;
        if (xa || wa) {
            if (grp + 1u < n_grp) qmm_frag::wait<1>();
            else qmm_frag::wait<0>();
        }
        __syncthreads();
        if (grp + 2u < n_grp) load_stage((grp + 2u) % STAGES, grp + 2u);

        float sum[2][2][4] = {};
        #pragma unroll
        for (unsigned ck = 0u; ck < 4u; ++ck) {
            uint32_t a[2][4];
            const unsigned c_a0 = ((ck * 2u + a_chi) ^ (a_lr0 & 7u)) * 8u;
            const unsigned c_a1 = ((ck * 2u + a_chi) ^ (a_lr1 & 7u)) * 8u;
            qmm_frag::ldmatrix4(a[0], &s_A[cur][a_lr0][c_a0]);
            qmm_frag::ldmatrix4(a[1], &s_A[cur][a_lr1][c_a1]);

            #pragma unroll
            for (unsigned nj = 0u; nj < 2u; ++nj) {
                const unsigned nr = wn * 16u + nj * 8u + g;
                const unsigned woff = (ck ^ ((nr >> 1) & 3u)) * 16u;
                const uint32_t u0 = *reinterpret_cast<const uint16_t*>(&s_W[cur][nr][woff + tg * 2u]);
                const uint32_t u1 = *reinterpret_cast<const uint16_t*>(&s_W[cur][nr][woff + 8u + tg * 2u]);
                const uint32_t b0 = gs64_i8x2_to_bf16x2(u0);
                const uint32_t b1 = gs64_i8x2_to_bf16x2(u1);
                qmm_frag::mma(sum[0][nj], a[0], b0, b1);
                qmm_frag::mma(sum[1][nj], a[1], b0, b1);
            }
        }
        #pragma unroll
        for (unsigned nj = 0u; nj < 2u; ++nj) {
            const unsigned sc_col = wn * 16u + nj * 8u + tg * 2u;
            const float sc0 = s_S[cur][sc_col];
            const float sc1 = s_S[cur][sc_col + 1u];
            #pragma unroll
            for (unsigned mi = 0u; mi < 2u; ++mi) {
                tot[mi][nj][0] = fmaf(sum[mi][nj][0], sc0, tot[mi][nj][0]);
                tot[mi][nj][1] = fmaf(sum[mi][nj][1], sc1, tot[mi][nj][1]);
                tot[mi][nj][2] = fmaf(sum[mi][nj][2], sc0, tot[mi][nj][2]);
                tot[mi][nj][3] = fmaf(sum[mi][nj][3], sc1, tot[mi][nj][3]);
            }
        }
    }

    #pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
        const size_t mr0 = m0 + wm * 32u + mi * 16u + g;
        const size_t mr1 = mr0 + 8u;
        #pragma unroll
        for (unsigned nj = 0u; nj < 2u; ++nj) {
            const size_t nc0 = n0 + wn * 16u + nj * 8u + tg * 2u;
            const bool n0_ok = nc0 < N;
            const bool n1_ok = nc0 + 1u < N;
            if (mr0 < M && n0_ok) {
                __nv_bfloat16* p0 = y + mr0 * N + nc0;
                if (n1_ok && ((reinterpret_cast<uintptr_t>(p0) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(p0) =
                        __floats2bfloat162_rn(tot[mi][nj][0], tot[mi][nj][1]);
                } else {
                    p0[0] = __float2bfloat16_rn(tot[mi][nj][0]);
                    if (n1_ok) p0[1] = __float2bfloat16_rn(tot[mi][nj][1]);
                }
            }
            if (mr1 < M && n0_ok) {
                __nv_bfloat16* p1 = y + mr1 * N + nc0;
                if (n1_ok && ((reinterpret_cast<uintptr_t>(p1) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(p1) =
                        __floats2bfloat162_rn(tot[mi][nj][2], tot[mi][nj][3]);
                } else {
                    p1[0] = __float2bfloat16_rn(tot[mi][nj][2]);
                    if (n1_ok) p1[1] = __float2bfloat16_rn(tot[mi][nj][3]);
                }
            }
        }
    }
}

} // namespace utq

extern "C" __global__ void __launch_bounds__(128) utq_int8_gs64_bf16(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y,
    unsigned M, unsigned N, unsigned K) {
    (void)M;
    if (K <= 512) utq::gs64_short(w, scales, x, y, N, K);
    else utq::gs64_column(w, scales, x, y, N, K);
}

extern "C" __global__ void __launch_bounds__(128) utq_int8_gs64_splitk(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, float* partial,
    unsigned M, unsigned N, unsigned K) {
    if (N <= 32) utq::gs64_slice256(w, scales, x, partial, M, N, K);
    else utq::gs64_slice1024(w, scales, x, partial, M, N, K);
}

// Adds the K slices in ascending order; `cells` is M * N.
extern "C" __global__ void __launch_bounds__(128) utq_int8_gs64_splitk_reduce(
    const float* partial, __nv_bfloat16* y, unsigned cells, unsigned split) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    float sum = 0.0f;
    for (unsigned s = 0; s < split; ++s) sum += partial[size_t(s) * cells + i];
    y[i] = __float2bfloat16_rn(sum);
}

extern "C" __global__ void __launch_bounds__(256) utq_int8_gs64_tc_bf16(
    const int8_t* w, const __half* scales, const __nv_bfloat16* x, __nv_bfloat16* y,
    unsigned M, unsigned N, unsigned K) {
    utq::gs64_tile(w, scales, x, y, M, N, K);
}
