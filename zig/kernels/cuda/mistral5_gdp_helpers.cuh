// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) GDP-3 warp-level and TF32 MMA device helpers.
#pragma once

namespace tf_ml5_gdp {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float load_scalar(const void* p, int64_t idx, int dtype) {
    if (dtype == 1) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

// Convert FP32 register to TF32 (.b32) using hardware round-to-nearest-away.
__device__ __forceinline__ uint32_t to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

// Hardware Tensor Core mma.m16n8k8 (TF32 inputs, FP32 accumulator): d += a @ b.
__device__ __forceinline__ void mma_m16n8k8_tf32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// L2-normalize a 128-element BF16 vector into shared memory float[128] using 1 warp (4 elements per lane).
__device__ __forceinline__ void load_norm_vec128_warp(const __nv_bfloat16* __restrict__ src, float* s_vec, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);
    const float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    const float inv = rsqrtf(sq + L2_EPS);
    *reinterpret_cast<float4*>(s_vec + lane * 4) = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    __syncwarp();
}

// Apply one Householder rank-1 delta-rule update (optionally applying token decay first when do_decay=true).
__device__ __forceinline__ void gdp_householder_update_warp(
    float (&S_reg)[32], const __nv_bfloat16* __restrict__ k_u, const __nv_bfloat16* __restrict__ v_u,
    bool do_decay, float g_log, float beta_u, float* s_qk, int lane, int v_row, int k_lane) {
    if (do_decay) {
        const float decay = expf(g_log);
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] *= decay;
    }
    load_norm_vec128_warp(k_u, s_qk, lane);
    const float v_val = __bfloat162float(v_u[v_row]);
    const float4* kp4 = reinterpret_cast<const float4*>(s_qk + k_lane * 32);
    float4 kv[8];
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kv[i] = kp4[i];
        dot = fmaf(S_reg[i * 4 + 0], kv[i].x, dot);
        dot = fmaf(S_reg[i * 4 + 1], kv[i].y, dot);
        dot = fmaf(S_reg[i * 4 + 2], kv[i].z, dot);
        dot = fmaf(S_reg[i * 4 + 3], kv[i].w, dot);
    }
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);

    const float delta = beta_u * (v_val - dot);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        S_reg[i * 4 + 0] = fmaf(delta, kv[i].x, S_reg[i * 4 + 0]);
        S_reg[i * 4 + 1] = fmaf(delta, kv[i].y, S_reg[i * 4 + 1]);
        S_reg[i * 4 + 2] = fmaf(delta, kv[i].z, S_reg[i * 4 + 2]);
        S_reg[i * 4 + 3] = fmaf(delta, kv[i].w, S_reg[i * 4 + 3]);
    }
    __syncwarp();
}

// Full token step on register-resident S_reg[32]: decay + 3 Householder updates + q-read.
__device__ __forceinline__ void gdp_step_token_warp(
    float (&S_reg)[32], const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr, float g_log, const float* __restrict__ beta3,
    __nv_bfloat16* __restrict__ o_ptr, float* s_qk, int lane, int v_row, int k_lane) {
#pragma unroll
    for (int u = 0; u < NH; ++u) {
        gdp_householder_update_warp(
            S_reg, k_ptr + u * DK, v_ptr + u * DV, u == 0, g_log, beta3[u], s_qk, lane, v_row, k_lane);
    }
    load_norm_vec128_warp(q_ptr, s_qk, lane);
    const float4* qp4 = reinterpret_cast<const float4*>(s_qk + k_lane * 32);
    float out_dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 qv = qp4[i];
        out_dot = fmaf(S_reg[i * 4 + 0], qv.x, out_dot);
        out_dot = fmaf(S_reg[i * 4 + 1], qv.y, out_dot);
        out_dot = fmaf(S_reg[i * 4 + 2], qv.z, out_dot);
        out_dot = fmaf(S_reg[i * 4 + 3], qv.w, out_dot);
    }
    out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 1);
    out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 2);
    if (k_lane == 0) o_ptr[v_row] = __float2bfloat16_rn(out_dot * Q_SCALE);
    __syncwarp();
}

__device__ __forceinline__ void load_state32(const float* src, float (&S_reg)[32]) {
    const float4* sp = reinterpret_cast<const float4*>(src);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f = sp[i];
        S_reg[i * 4 + 0] = f.x;
        S_reg[i * 4 + 1] = f.y;
        S_reg[i * 4 + 2] = f.z;
        S_reg[i * 4 + 3] = f.w;
    }
}

__device__ __forceinline__ void store_state32(float* dst, const float (&S_reg)[32]) {
    float4* dp = reinterpret_cast<float4*>(dst);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
    }
}

}  // namespace tf_ml5_gdp

