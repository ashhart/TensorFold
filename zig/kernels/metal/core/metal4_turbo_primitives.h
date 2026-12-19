// Reusable Apple Silicon Metal 3.1/4.x roofline primitives: Q4G64 TGSM-xsum GEMV and branchless MXFP4 dot32.
#pragma once
#include <metal_stdlib>
using namespace metal;

constant float TF_FP4_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float tf_e8m0_scale(uchar e) {
    if (e == 255u) return NAN;
    return as_type<float>(e == 0u ? 0x00400000u : (uint(e) << 23u));
}

// Branchless 32-element MXFP4 dot product for 16B-aligned Private weight buffers (hoisted uint4 load).
inline float tf_mxfp4_dot32_u4(uint4 qw, uchar e_scale, const threadgroup bfloat* x32) {
    const float sc = tf_e8m0_scale(e_scale);
    const uint words[4] = { qw.x, qw.y, qw.z, qw.w };
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint p = words[w];
        const int base = w * 8;
        acc += TF_FP4_LUT[p & 0xFu] * float(x32[base + 0]);
        acc += TF_FP4_LUT[(p >> 4u) & 0xFu] * float(x32[base + 1]);
        acc += TF_FP4_LUT[(p >> 8u) & 0xFu] * float(x32[base + 2]);
        acc += TF_FP4_LUT[(p >> 12u) & 0xFu] * float(x32[base + 3]);
        acc += TF_FP4_LUT[(p >> 16u) & 0xFu] * float(x32[base + 4]);
        acc += TF_FP4_LUT[(p >> 20u) & 0xFu] * float(x32[base + 5]);
        acc += TF_FP4_LUT[(p >> 24u) & 0xFu] * float(x32[base + 6]);
        acc += TF_FP4_LUT[(p >> 28u) & 0xFu] * float(x32[base + 7]);
    }
    return acc * sc;
}

// Branchless 32-element MXFP4 dot product for 2B-aligned zero-copy mmap weight buffers (packed_ushort4).
inline float tf_mxfp4_dot32_unaligned(const device uchar* p16, uchar e_scale, const threadgroup bfloat* x32) {
    const device packed_ushort4* u0 = (const device packed_ushort4*)p16;
    const device packed_ushort4* u1 = (const device packed_ushort4*)(p16 + 8);
    const packed_ushort4 a = u0[0];
    const packed_ushort4 b = u1[0];
    const uint4 qw = uint4(
        uint(a.x) | (uint(a.y) << 16u),
        uint(a.z) | (uint(a.w) << 16u),
        uint(b.x) | (uint(b.y) << 16u),
        uint(b.z) | (uint(b.w) << 16u)
    );
    return tf_mxfp4_dot32_u4(qw, e_scale, x32);
}

// Cooperative 128-thread TGSM group-64 x-sum precomputation for affine Q4G64/Q6G64 GEMV.
inline void tf_precompute_g64_xsum(
    const device bfloat* x_row,
    threadgroup float* t_xsum,
    uint K,
    uint tid
) {
    const uint n_groups = K >> 6u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    for (uint g = sg; g < n_groups; g += 4u) {
        const uint k0 = (g << 6u) + (lane << 1u);
        const float s = float(x_row[k0]) + float(x_row[k0 + 1u]);
        const float tot = simd_sum(s);
        if (lane == 0u) t_xsum[g] = tot;
    }
}

// 128-thread Q4G64 dot product for one output row using Private|untracked vectorized uint loads.
inline float tf_q4g64_row_dot(
    const device uint* w_row,
    const device bfloat* sc_row,
    const device bfloat* bi_row,
    const device bfloat* x_row,
    const threadgroup float* t_xsum,
    uint K,
    uint tid
) {
    const uint n_groups = K >> 6u;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint pair_in_g = lane & 7u;
    const uint g_lane = lane >> 3u;
    float acc = 0.0f;
    for (uint g = sg * 4u + g_lane; g < n_groups; g += 16u) {
        const uint packed = w_row[g * 8u + pair_in_g];
        const uint k0 = (g << 6u) + (pair_in_g << 3u);
        const float sc = float(sc_row[g]);
        const float bi = float(bi_row[g]);
        float dot = 0.0f;
        dot = fma(float((packed >> 0u) & 0xFu), float(x_row[k0 + 0u]), dot);
        dot = fma(float((packed >> 4u) & 0xFu), float(x_row[k0 + 1u]), dot);
        dot = fma(float((packed >> 8u) & 0xFu), float(x_row[k0 + 2u]), dot);
        dot = fma(float((packed >> 12u) & 0xFu), float(x_row[k0 + 3u]), dot);
        dot = fma(float((packed >> 16u) & 0xFu), float(x_row[k0 + 4u]), dot);
        dot = fma(float((packed >> 20u) & 0xFu), float(x_row[k0 + 5u]), dot);
        dot = fma(float((packed >> 24u) & 0xFu), float(x_row[k0 + 6u]), dot);
        dot = fma(float((packed >> 28u) & 0xFu), float(x_row[k0 + 7u]), dot);
        acc = fma(dot, sc, acc);
        if (pair_in_g == 0u) acc = fma(t_xsum[g], bi, acc);
    }
    return acc;
}
