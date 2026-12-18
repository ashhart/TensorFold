// Native CUDA Engram _fuse_dec epilogue (TF_DSV41_CUDA_FUSE_DEC), bit-exact to Triton engram_dec._fuse_dec.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common/cp_async.cuh"
#include "common/l2_policy.cuh"

namespace dsv41_glue {

__device__ __forceinline__ void ef_widen8(uint4 v, float (&f)[8]) {
    f[0] = __uint_as_float(v.x << 16);
    f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16);
    f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16);
    f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16);
    f[7] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ uint32_t ef_bfbits(float x) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ uint4 ef_pack_bf16x8(const float (&f)[8]) {
    return make_uint4(ef_bfbits(f[0]) | (ef_bfbits(f[1]) << 16), ef_bfbits(f[2]) | (ef_bfbits(f[3]) << 16),
                      ef_bfbits(f[4]) | (ef_bfbits(f[5]) << 16), ef_bfbits(f[6]) | (ef_bfbits(f[7]) << 16));
}

__device__ __forceinline__ float ef_max_noftz(float a, float b) {
    float y;
    asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float ef_ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ef_div_full(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

// Grid (4, R, 1), block (128, 1, 1): 1 CTA per (stream h, row r); warps 0..2 sum sp, sx, sk in d = 0..D-1 order.
extern "C" __global__ void __launch_bounds__(128)
dsv41_engram_fuse_dec(uint16_t* __restrict__ X, long long x_stride, const uint16_t* __restrict__ KV,
                      long long kv_stride, const float* __restrict__ QK, const float* __restrict__ KEEP,
                      float* __restrict__ GATE, int R, int D, float eps, float clamp, float sqrt_d, int has_keep,
                      int has_gate) {
    const int h = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (h >= 4 || r >= R || D <= 0) return;

    __shared__ __align__(16) uint16_t x_sh[5120];
    __shared__ __align__(16) float c_sh[3][1024];
    __shared__ float red_sh[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t pol_last = tf_common::l2_evict_last_policy();
    const uint64_t pol_first = tf_common::l2_evict_first_policy();

    uint16_t* x_rh = X + static_cast<size_t>(r) * static_cast<size_t>(x_stride) + static_cast<size_t>(h) * static_cast<size_t>(D);
    const uint16_t* k_rh = KV + static_cast<size_t>(r) * static_cast<size_t>(kv_stride) + static_cast<size_t>(h) * static_cast<size_t>(D);
    const uint16_t* v_r = KV + static_cast<size_t>(r) * static_cast<size_t>(kv_stride) + 4ull * static_cast<size_t>(D);
    const float* q_h = QK + static_cast<size_t>(h) * static_cast<size_t>(D);

    float acc = 0.0f;

    if (D == 5120) {
        uint4 xv = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(x_rh + tid * 8), pol_last);
        uint4 kv = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(k_rh + tid * 8), pol_first);
        uint4 q0 = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(q_h + tid * 8));
        uint4 q1 = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(q_h + tid * 8 + 4));

        for (int t = 0; t < 5; ++t) {
            *reinterpret_cast<uint4*>(x_sh + t * 1024 + tid * 8) = xv;
            float xf[8], kf[8], qf[8];
            ef_widen8(xv, xf);
            ef_widen8(kv, kf);
            qf[0] = __uint_as_float(q0.x);
            qf[1] = __uint_as_float(q0.y);
            qf[2] = __uint_as_float(q0.z);
            qf[3] = __uint_as_float(q0.w);
            qf[4] = __uint_as_float(q1.x);
            qf[5] = __uint_as_float(q1.y);
            qf[6] = __uint_as_float(q1.z);
            qf[7] = __uint_as_float(q1.w);

            float p0[8], p1[8], p2[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                p0[i] = __fmul_rn(__fmul_rn(xf[i], qf[i]), kf[i]);
                p1[i] = __fmul_rn(xf[i], xf[i]);
                p2[i] = __fmul_rn(kf[i], kf[i]);
            }
            *reinterpret_cast<float4*>(&c_sh[0][tid * 8]) = make_float4(p0[0], p0[1], p0[2], p0[3]);
            *reinterpret_cast<float4*>(&c_sh[0][tid * 8 + 4]) = make_float4(p0[4], p0[5], p0[6], p0[7]);
            *reinterpret_cast<float4*>(&c_sh[1][tid * 8]) = make_float4(p1[0], p1[1], p1[2], p1[3]);
            *reinterpret_cast<float4*>(&c_sh[1][tid * 8 + 4]) = make_float4(p1[4], p1[5], p1[6], p1[7]);
            *reinterpret_cast<float4*>(&c_sh[2][tid * 8]) = make_float4(p2[0], p2[1], p2[2], p2[3]);
            *reinterpret_cast<float4*>(&c_sh[2][tid * 8 + 4]) = make_float4(p2[4], p2[5], p2[6], p2[7]);
            __syncthreads();

            if (t + 1 < 5) {
                const int coln = (t + 1) * 1024 + tid * 8;
                xv = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(x_rh + coln), pol_last);
                kv = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(k_rh + coln), pol_first);
                q0 = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(q_h + coln));
                q1 = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(q_h + coln + 4));
            }

            if (warp < 3 && lane == 0) {
                const float4* rc = reinterpret_cast<const float4*>(c_sh[warp]);
#pragma unroll 16
                for (int j = 0; j < 256; ++j) {
                    const float4 v4 = rc[j];
                    acc = __fadd_rn(acc, v4.x);
                    acc = __fadd_rn(acc, v4.y);
                    acc = __fadd_rn(acc, v4.z);
                    acc = __fadd_rn(acc, v4.w);
                }
            }
            if (t + 1 < 5) __syncthreads();
        }
    } else {
        const int NT = (D + 1023) >> 10;
        for (int t = 0; t < NT; ++t) {
            const int col = t * 1024 + tid * 8;
            float p0[8], p1[8], p2[8];
            if (col < D) {
                const uint4 xv = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(x_rh + col), pol_last);
                const uint4 kv = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(k_rh + col), pol_first);
                const uint4 q0 = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(q_h + col));
                const uint4 q1 = tf_common::ld_nc_evict_first(reinterpret_cast<const uint4*>(q_h + col + 4));
                if (D <= 5120) *reinterpret_cast<uint4*>(x_sh + col) = xv;
                float xf[8], kf[8], qf[8];
                ef_widen8(xv, xf);
                ef_widen8(kv, kf);
                qf[0] = __uint_as_float(q0.x);
                qf[1] = __uint_as_float(q0.y);
                qf[2] = __uint_as_float(q0.z);
                qf[3] = __uint_as_float(q0.w);
                qf[4] = __uint_as_float(q1.x);
                qf[5] = __uint_as_float(q1.y);
                qf[6] = __uint_as_float(q1.z);
                qf[7] = __uint_as_float(q1.w);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p0[i] = __fmul_rn(__fmul_rn(xf[i], qf[i]), kf[i]);
                    p1[i] = __fmul_rn(xf[i], xf[i]);
                    p2[i] = __fmul_rn(kf[i], kf[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p0[i] = 0.0f;
                    p1[i] = 0.0f;
                    p2[i] = 0.0f;
                }
            }
            *reinterpret_cast<float4*>(&c_sh[0][tid * 8]) = make_float4(p0[0], p0[1], p0[2], p0[3]);
            *reinterpret_cast<float4*>(&c_sh[0][tid * 8 + 4]) = make_float4(p0[4], p0[5], p0[6], p0[7]);
            *reinterpret_cast<float4*>(&c_sh[1][tid * 8]) = make_float4(p1[0], p1[1], p1[2], p1[3]);
            *reinterpret_cast<float4*>(&c_sh[1][tid * 8 + 4]) = make_float4(p1[4], p1[5], p1[6], p1[7]);
            *reinterpret_cast<float4*>(&c_sh[2][tid * 8]) = make_float4(p2[0], p2[1], p2[2], p2[3]);
            *reinterpret_cast<float4*>(&c_sh[2][tid * 8 + 4]) = make_float4(p2[4], p2[5], p2[6], p2[7]);
            __syncthreads();

            const int valid_q = (min(1024, D - t * 1024)) >> 2;
            if (warp < 3 && lane == 0) {
                const float4* rc = reinterpret_cast<const float4*>(c_sh[warp]);
                for (int j = 0; j < valid_q; ++j) {
                    const float4 v4 = rc[j];
                    acc = __fadd_rn(acc, v4.x);
                    acc = __fadd_rn(acc, v4.y);
                    acc = __fadd_rn(acc, v4.z);
                    acc = __fadd_rn(acc, v4.w);
                }
            }
            __syncthreads();
        }
    }

    if (warp < 3 && lane == 0) red_sh[warp] = __fadd_rn(acc, 0.0f);
    __syncthreads();

    if (tid == 0) {
        const float dp = red_sh[0];
        const float sx = red_sh[1];
        const float sk = red_sh[2];
        const float fd = static_cast<float>(D);
        const float rxn = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sx, fd), eps)));
        const float rkn = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sk, fd), eps)));
        const float dot = __fdiv_rn(__fmul_rn(__fmul_rn(dp, rxn), rkn), sqrt_d);
        const float g = __fsqrt_rn(ef_max_noftz(fabsf(dot), clamp));
        const float sg = (dot < 0.0f) ? (-g) : g;
        const float log2e = __int_as_float(0x3FB8AA3B);
        float gate = ef_div_full(1.0f, __fadd_rn(ef_ex2_approx(__fmul_rn(-sg, log2e)), 1.0f));
        if (has_keep) gate = __fmul_rn(gate, KEEP[r]);
        if (has_gate) GATE[static_cast<size_t>(r) * 4 + h] = gate;
        red_sh[3] = __fadd_rn(gate, 0.0f);
    }
    __syncthreads();

    const float gate = red_sh[3];
    if (D == 5120) {
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const int col = t * 1024 + tid * 8;
            const uint4 xv = *reinterpret_cast<const uint4*>(x_sh + col);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_r + col);
            float xf[8], vf[8], yf[8];
            ef_widen8(xv, xf);
            ef_widen8(vv, vf);
#pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = __fadd_rn(xf[i], __fmul_rn(gate, vf[i]));
            tf_common::st_global_l2(reinterpret_cast<uint4*>(x_rh + col), ef_pack_bf16x8(yf), pol_last);
        }
    } else {
        const int n8 = D >> 3;
        for (int j = tid; j < n8; j += 128) {
            const int col = j * 8;
            const uint4 xv = (D <= 5120) ? *reinterpret_cast<const uint4*>(x_sh + col)
                                         : tf_common::ld_global_l2(reinterpret_cast<const uint4*>(x_rh + col), pol_last);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_r + col);
            float xf[8], vf[8], yf[8];
            ef_widen8(xv, xf);
            ef_widen8(vv, vf);
#pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = __fadd_rn(xf[i], __fmul_rn(gate, vf[i]));
            tf_common::st_global_l2(reinterpret_cast<uint4*>(x_rh + col), ef_pack_bf16x8(yf), pol_last);
        }
    }
}

}  // namespace dsv41_glue
