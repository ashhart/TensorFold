// Shared W4A16 MMA helpers for Muse Glimmer 1.5 fractional_q4 kernels (sm_80..sm_121, 0-spill).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/glue_math.cuh"
#include "common/reduce.cuh"

namespace mg_q4 {

using tf_common::block_sum_serial;
using tf_common::ld_nc_evict;
using tf_common::ld_nc_evict_pol;
using tf_common::rms_scale;
using tf_glue::rbf;
using tf_glue::tf_silu;

constexpr int kSmemStride = 264;  // 256 + 8 uint16 = 528B (16B-aligned, 0 bank conflicts).

__device__ __forceinline__ float dequant_q4_f32(uint32_t q, float sc, float off) {
    const float qf = __fsub_rn(__int_as_float(0x4B000000u | q), 8388608.0f);
    return __fmul_rn(__fadd_rn(qf, off), sc);
}

__device__ __forceinline__ uint16_t dequant_q4_bf16(uint32_t q, float sc, float off) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(dequant_q4_f32(q, sc, off)));
}

__device__ __forceinline__ uint32_t dequant_pair_bf162(uint32_t packed_byte, float sc, float off) {
    const float w0 = dequant_q4_f32(packed_byte & 0xFu, sc, off);
    const float w1 = dequant_q4_f32((packed_byte >> 4) & 0xFu, sc, off);
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(w0), "f"(w1));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t store_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ void load_a_tile(
    const uint16_t (*s_x)[kSmemStride], int k_off, int g, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&s_x[g][k_off]);
    const uint32_t* r8 = reinterpret_cast<const uint32_t*>(&s_x[g + 8][k_off]);
    a0 = r0[t];
    a1 = r8[t];
    a2 = r0[t + 4];
    a3 = r8[t + 4];
}

// L1-cached coalesced 128-bit load of 16x256 BF16 activation tile into SMEM (256 threads = 2 uint4/thread!).
__device__ __forceinline__ void load_x_group_256(
    uint16_t (*s_x)[kSmemStride], const uint16_t* __restrict__ x,
    int m0, int M, int K, int k_base) {
    const int tid = threadIdx.x;
    const int row_base = tid >> 5;  // 0..7
    const int col16 = tid & 31;     // 0..31 (32 x 8 bf16 = 256 cols)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const int r = row_base + rh * 8;
        const int gr = m0 + r;
        uint4* dst = reinterpret_cast<uint4*>(&s_x[r][col16 * 8]);
        if (gr < M) {
            *dst = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(gr) * static_cast<int64_t>(K) + k_base + col16 * 8));
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// L1-cached coalesced 128-bit load of 16x256 BF16 activation tile into SMEM (128 threads = 4 uint4/thread).
__device__ __forceinline__ void load_x_group_128(
    uint16_t (*s_x)[kSmemStride], const uint16_t* __restrict__ x,
    int m0, int M, int K, int k_base) {
    const int tid = threadIdx.x;
    const int row_base = tid >> 5;  // 0..3
    const int col16 = tid & 31;
#pragma unroll
    for (int rh = 0; rh < 4; ++rh) {
        const int r = row_base + rh * 4;
        const int gr = m0 + r;
        uint4* dst = reinterpret_cast<uint4*>(&s_x[r][col16 * 8]);
        if (gr < M) {
            *dst = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(gr) * static_cast<int64_t>(K) + k_base + col16 * 8));
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void eval_word_smem(
    const uint16_t (*s_x)[kSmemStride], uint32_t pack, int sub, float sc, float off,
    int g, int t, float& d0, float& d1, float& d2, float& d3) {
    uint32_t a0, a1, a2, a3;
    load_a_tile(s_x, sub * 32, g, t, a0, a1, a2, a3);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3,
                      dequant_pair_bf162(pack & 0xFFu, sc, off),
                      dequant_pair_bf162((pack >> 8) & 0xFFu, sc, off));
    load_a_tile(s_x, sub * 32 + 16, g, t, a0, a1, a2, a3);
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3,
                      dequant_pair_bf162((pack >> 16) & 0xFFu, sc, off),
                      dequant_pair_bf162((pack >> 24) & 0xFFu, sc, off));
}

__device__ __forceinline__ void eval_uint4_pair(
    const uint16_t (*s_x)[kSmemStride], uint4 w_lo, uint4 w_hi, uint32_t so,
    int g, int t, float& d0, float& d1, float& d2, float& d3) {
    const float sc = __half2float(__ushort_as_half(static_cast<uint16_t>(so & 0xFFFFu)));
    const float off = __half2float(__ushort_as_half(static_cast<uint16_t>(so >> 16)));
    eval_word_smem(s_x, w_lo.x, 0, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_lo.y, 1, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_lo.z, 2, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_lo.w, 3, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_hi.x, 4, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_hi.y, 5, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_hi.z, 6, sc, off, g, t, d0, d1, d2, d3);
    eval_word_smem(s_x, w_hi.w, 7, sc, off, g, t, d0, d1, d2, d3);
}

__device__ __forceinline__ void store_mma_tile(
    void* __restrict__ out, int out_f32, int M, int N, int m0, int n0,
    int g, int t, float d0, float d1, float d2, float d3) {
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const int c0 = n0 + t * 2;
    const int c1 = c0 + 1;
    if (out_f32) {
        float* of = static_cast<float*>(out);
        if (r0 < M) {
            const int64_t base = static_cast<int64_t>(r0) * static_cast<int64_t>(N);
            if (c0 < N) of[base + c0] = d0;
            if (c1 < N) of[base + c1] = d1;
        }
        if (r1 < M) {
            const int64_t base = static_cast<int64_t>(r1) * static_cast<int64_t>(N);
            if (c0 < N) of[base + c0] = d2;
            if (c1 < N) of[base + c1] = d3;
        }
    } else {
        uint16_t* ob = static_cast<uint16_t*>(out);
        if (r0 < M) {
            const int64_t base = static_cast<int64_t>(r0) * static_cast<int64_t>(N);
            if (c0 < N) ob[base + c0] = store_bf16(d0);
            if (c1 < N) ob[base + c1] = store_bf16(d1);
        }
        if (r1 < M) {
            const int64_t base = static_cast<int64_t>(r1) * static_cast<int64_t>(N);
            if (c0 < N) ob[base + c0] = store_bf16(d2);
            if (c1 < N) ob[base + c1] = store_bf16(d3);
        }
    }
}

__device__ __forceinline__ uint32_t comp4(uint4 v, int i) {
    return (i == 0) ? v.x : ((i == 1) ? v.y : ((i == 2) ? v.z : v.w));
}

}  // namespace mg_q4
