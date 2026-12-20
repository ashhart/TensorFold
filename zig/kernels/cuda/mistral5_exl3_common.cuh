// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) non-gated 2-matrix latent-1536 EXL3 grouped...
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "exl3_block/experts_grouped.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"

namespace tf_ml5_exl3 {

using tf_exl3x::cb_pair;
using tf_exl3x::decode_tile;
using tf_exl3x::Fmt;
using tf_exl3x::LaneMap;
using tf_exl3x::mma16816;

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr int EMAX = 512;                          // Supports E up to 512 inclusive (Flash-422B: E = 512)

__device__ __forceinline__ float bf16r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Non-gated tanh-clamped squared ReLU: relu(scale * tanh(x * inv_scale))^2. act_mode == 0: matches Mistral moe.py BF...
__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp_scale, int act_mode) {
    float v = x;
    if (clamp_scale > 0.0f) {
        v = clamp_scale * tanhf(x * inv_clamp_scale);
    }
    if (act_mode == 0) {
        v = bf16r(v);
        const float r = v > 0.0f ? v : 0.0f;
        return bf16r(r * r);
    }
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}

// Fixed-order 128-point unscaled Walsh-Hadamard transform (4 fp32 values per lane across 32 lanes).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

__device__ __forceinline__ void store_out(float* o, float v) { *o = v; }
__device__ __forceinline__ void store_out(__nv_bfloat16* o, float v) { *o = __float2bfloat16_rn(v); }

// C ABI argument structs (extern "C" launchable from Zig / C++ host wrappers).

struct GroupArgs {
    const int* pick;   // int32 [R * slots], expert id in [0, E) or < 0 for padded/skipped slot
    int* uids;         // int32 [nexp_max], distinct routed experts in ascending id order
    int* ucount;       // int32 [1], number of distinct routed experts
    int* members;      // int32 [nexp_max, maxm], (row << 5) | slot, -1 padded
    int rows;
    int slots;         // Flash-422B: 10 (must be <= 32)
    int experts;       // Flash-422B: 512 (must be <= EMAX = 512)
    int maxm;
};

struct RotInArgs {
    const void* x;     // bf16 or fp16 [rows, x_stride] (latent dim K = 1536)
    int x_stride;
    int x_dtype;       // 0: fp16, 1: bf16
    const int* pick;   // int32 [rows * slots]
    const half* suh;   // fp16 [E, K] (w1 input Hadamard sign/scale)
    half* out;         // fp16 [P, K] (P = rows * slots)
    int k;             // 1536 (multiple of 128)
    int slots;         // 10
    int experts;       // 512
};

// Decode / small-M non-gated grouped GEMV (w1 or w2, MATS = 1).
struct DecodeArgs {
    const half* x;        // fp16 [P, K], rotated inputs (Xh1 for w1, Xh2 for w2)
    const int64_t* tp;    // int64 [E], device pointer to expert e's trellis words [K/16, N/16, 4*K2] (0 if pruned)
    const int* k2;        // int32 [E], half-bits per weight: 0 (pruned/zero), or 2..12 (1.0..6.0 bpw)
    const int* uids;      // int32 [nexp_max]
    const int* ucount;    // int32 [1]
    const int* members;   // int32 [nexp_max, maxm]
    float* z;             // fp32 [SK, P, N] (used only when SK > 1 / unfused)
    int k;                // w1: 1536, w2: 7168
    int n;                // w1: 7168, w2: 1536
    int p;                // P = rows * slots
    int sk;               // K-splits (1 for fused zero-Z-DRAM path; 2/4 for high-SM sm_120 split-K)
    int maxm;
    int slots;            // 10
    int experts;          // 512
};

// Epilogue / fused tail parameters for w1 (clamped ReLU^2 -> Xh2) or w2 (combine -> out_latent).
struct DecodeEpiArgs {
    const int* pick;        // int32 [P]
    const half* svh;        // w1: svh_w1 [E, 7168]; w2: svh_w2 [E, 1536]
    const half* suh_next;   // w1: suh_w2 [E, 7168]; w2: null
    half* xd_out;           // w1: Xh2 [P, 7168] fp16; w2: null
    float* y_out;           // w2: y [P, 1536] fp32 (per-slot buffer for combine); w1: null
    const float* wts;       // w2: [rows, slots] fp32 routing weights (with routed_scale folded or scale arg)
    void* combined_out;     // w2: [rows, 1536] fp32 or bf16; w1: null
    int* ticket;            // w2 fused combine: int32 [rows * (N/128)], zero-initialized, auto-reset by last arriver
    float clamp_scale;      // w1: 16.0f (<= 0 disables tanh clamp)
    float inv_clamp_scale;  // w1: 0.0625f
    int act_mode;           // 0: bf16-rounded clamped_relu2, 1: fp32 clamped_relu2
    int out_dtype;          // w2 combined_out: 0 = fp32, 1 = bf16
};

// Prefill planner + non-gated grouped GEMM (x3gm2-style, MATS = 1, XM = 1).
struct PlanArgs {
    const int* pick;   // int32 [P], expert id in [0, E) or sentinel E for skipped
    int* order;        // int32 [P]
    int* pe;           // int32 [tmax], pass -> expert
    int* poff;         // int32 [tmax], pass -> start offset in order
    int* pcnt;         // int32 [tmax], pass -> member count (<= bm)
    int* npass;        // int32 [1]
    int p;
    int experts;       // 512 (<= EMAX)
    int bm;            // 64 or 128
};

struct PrefillArgs {
    const half* x;          // fp16 [P, K]
    const int64_t* tp;      // int64 [E], trellis pointer per expert (0 if k2 == 0)
    const int* k2e;         // int32 [E], half-bits per expert: 0 (pruned) or 2..12
    const int* order;       // int32 [P]
    const int* pe;          // int32 [npass]
    const int* poff;        // int32 [npass]
    const int* pcnt;        // int32 [npass]
    const int* npass;       // int32 [1]
    int* ticket;            // int32 [1] zeroed for work-stealing, or null for static stride
    const half* svh;        // fp16 [E, N]
    const half* suh_next;   // w1: suh_w2 [E, N]; w2: null
    half* xd_out;           // w1: fp16 [P, N]; w2: null
    float* y_out;           // w2: fp32 [P, N]; w1: null
    int k;
    int n;
    float clamp_scale;      // 16.0f
    float inv_clamp_scale;  // 0.0625f
    int act_mode;           // 0: bf16-rounded, 1: fp32
};

struct CombineArgs {
    const float* y;       // fp32 [P, D]
    const float* wts;     // fp32 [rows, slots]
    void* out;            // fp32 or bf16 [rows, D]
    int rows;
    int d;                // 1536
    int slots;            // 10
    int out_dtype;        // 0: fp32, 1: bf16
};

}  // namespace tf_ml5_exl3
