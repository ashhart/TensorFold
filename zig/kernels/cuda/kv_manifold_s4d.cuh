// Signed-4D 16-Shape (S4D-2b / S4D-2b++) CUDA vector codec and 2-op SWAR FP8 LUT (0-spill).
#pragma once

namespace tf_kv_manifold {

constexpr int kCausalPageSize = 16;
constexpr int kCausalMacroPeriod = 4;

// ManifoldKV v4 P=16, M=4 Causal Anchor-Page index helpers (100% APC prefix-invariant).
__host__ __device__ constexpr int causal_anchor_page(int logical_page_idx, int macro_period = kCausalMacroPeriod) {
    return (logical_page_idx / macro_period) * macro_period;
}

__host__ __device__ constexpr bool is_causal_anchor_page(int logical_page_idx, int macro_period = kCausalMacroPeriod) {
    return (logical_page_idx % macro_period) == 0;
}

// 0-byte DC gate packing into bit 15 of positive FP16 scale (ManifoldKV v2/v3/v4 wire invariant).
__device__ __forceinline__ uint16_t pack_scale_with_gate(float positive_scale, bool use_dc) {
    const float clamped = (!(positive_scale > 0.0f)) ? 0.0f : (positive_scale > 65504.0f ? 65504.0f : positive_scale);
    const uint16_t mag = __half_as_ushort(__float2half(clamped)) & (uint16_t)0x7FFFu;
    return use_dc ? (uint16_t)(mag | (uint16_t)0x8000u) : mag;
}

__device__ __forceinline__ float unpack_scale_with_gate(uint16_t packed, bool& use_dc) {
    use_dc = (packed & (uint16_t)0x8000u) != 0u;
    return __half2float(__ushort_as_half((uint16_t)(packed & (uint16_t)0x7FFFu)));
}

// Warp-level exact residual-energy DC gate: true iff ||rot - mu||^2 < ||rot||^2.
__device__ __forceinline__ bool dc_gate_warp(const float (&rot)[8], const float (&mu)[8]) {
    float e_raw = 0.0f, e_res = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float r = rot[i];
        const float d = r - mu[i];
        e_raw = fmaf(r, r, e_raw);
        e_res = fmaf(d, d, e_res);
    }
    return warp_sum(e_res) < warp_sum(e_raw);
}

// Universal N(0, I_4) positive-orthant 16-shape codebook (16 shapes x 16 signs = 256 codewords).
__device__ __constant__ float kS4dShapes16[16][4] = {
    {0.3606643f, 0.3606643f, 0.3606643f, 0.3606643f},
    {1.1860672f, 0.4364638f, 0.4364638f, 0.4364638f},
    {0.4364638f, 1.1860672f, 0.4364638f, 0.4364638f},
    {0.4364638f, 0.4364638f, 1.1860672f, 0.4364638f},
    {0.4364638f, 0.4364638f, 0.4364638f, 1.1860672f},
    {1.4812199f, 1.4812199f, 0.5284678f, 0.5284678f},
    {1.4812199f, 0.5284678f, 1.4812199f, 0.5284678f},
    {1.4812199f, 0.5284678f, 0.5284678f, 1.4812199f},
    {0.5284678f, 1.4812199f, 1.4812199f, 0.5284678f},
    {0.5284678f, 1.4812199f, 0.5284678f, 1.4812199f},
    {0.5284678f, 0.5284678f, 1.4812199f, 1.4812199f},
    {2.3034594f, 0.5920911f, 0.5920911f, 0.5920911f},
    {0.5920911f, 2.3034594f, 0.5920911f, 0.5920911f},
    {0.5920911f, 0.5920911f, 2.3034594f, 0.5920911f},
    {0.5920911f, 0.5920911f, 0.5920911f, 2.3034594f},
    {1.4932555f, 1.4932555f, 1.4932555f, 1.4932555f},
};

__device__ __constant__ float kS4dHalfNormSq16[16] = {
    0.2601575f, 0.9891285f, 0.9891285f, 0.9891285f, 0.9891285f,
    2.4732908f, 2.4732908f, 2.4732908f, 2.4732908f, 2.4732908f, 2.4732908f,
    3.1788205f, 3.1788205f, 3.1788205f, 3.1788205f, 4.4596240f,
};

// Pre-packed FP8 E4M3FNx4 constants for all 16 S4D-2b shapes (1-cycle load, 0 runtime FP8 cvts).
__device__ __constant__ uint32_t kS4dShapes16Fp8[16] = {
    0x2C2C2C2Cu, 0x2E2E2E39u, 0x2E2E392Eu, 0x2E392E2Eu,
    0x392E2E2Eu, 0x30303C3Cu, 0x303C303Cu, 0x3C30303Cu,
    0x303C3C30u, 0x3C303C30u, 0x3C3C3030u, 0x31313141u,
    0x31314131u, 0x31413131u, 0x41313131u, 0x3C3C3C3Cu,
};

// 64B warp-register FP8x4 LUT for S4D-2b: 2-op SWAR sign spread XORs bits 4..7 onto bits 7,15,23,31.
struct WarpLutS4dFp8 {
    uint32_t shape_fp8x4;

    __device__ __forceinline__ explicit WarpLutS4dFp8(int lane) {
        shape_fp8x4 = (lane < 16) ? kS4dShapes16Fp8[lane] : 0u;
    }

    __device__ __forceinline__ uint32_t decode4_fp8(uint32_t byte_code) const {
        const uint32_t mag = __shfl_sync(0xffffffffu, shape_fp8x4, (int)(byte_code & 15u));
        const uint32_t sgn = ((byte_code >> 4) * 0x10204080u) & 0x80808080u;
        return mag ^ sgn;
    }
};

// Encode 4 unit-RMS coordinates into one S4D-2b byte = (neg_mask4 << 4) | shape_idx.
__device__ __forceinline__ uint8_t s4d_encode4(float x0, float x1, float x2, float x3) {
    const uint32_t sgn = ((x0 < 0.0f) ? 1u : 0u) | ((x1 < 0.0f) ? 2u : 0u) |
                         ((x2 < 0.0f) ? 4u : 0u) | ((x3 < 0.0f) ? 8u : 0u);
    const float a0 = fabsf(x0), a1 = fabsf(x1), a2 = fabsf(x2), a3 = fabsf(x3);
    float best_score = 1e30f;
    uint32_t best_idx = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        const float dot = fmaf(a0, kS4dShapes16[k][0],
                          fmaf(a1, kS4dShapes16[k][1],
                          fmaf(a2, kS4dShapes16[k][2], a3 * kS4dShapes16[k][3])));
        const float score = kS4dHalfNormSq16[k] - dot;
        if (score < best_score) {
            best_score = score;
            best_idx = k;
        }
    }
    return (uint8_t)((sgn << 4) | best_idx);
}

// Decode 2 packed S4D-2b bytes (8 elements) into FP8 E4M3FN uint2 in 2 warp shuffles + 2 XORs.
__device__ __forceinline__ uint2 decode_row8_s4d_fp8_unscaled(uint16_t packed_s4d2, const WarpLutS4dFp8& lut) {
    return make_uint2(lut.decode4_fp8((uint32_t)(packed_s4d2 & 0xFFu)),
                      lut.decode4_fp8((uint32_t)((packed_s4d2 >> 8) & 0xFFu)));
}

// Quantize one normalized 256-dim rotated row into S4D-2b 64B payload + separate FP16 scale.
template <bool IS_KEY>
__device__ __forceinline__ void quant_row_s4d_2b_rotated(const float (&rot)[8], int lane, uint8_t* qs,
                                                         uint16_t* scale_out, int pos, uint16_t* sink_fp16,
                                                         uint32_t* sink_mask) {
    if (pos >= 0 && pos < kNumSinks && sink_fp16 != nullptr) {
        uint16_t* srow = sink_fp16 + (size_t)pos * kHeadDim + lane * 8;
        uint4 s4;
        uint32_t* sp = reinterpret_cast<uint32_t*>(&s4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __floats2half2_rn(rot[2 * i], rot[2 * i + 1]);
            sp[i] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(srow) = s4;
        if (lane == 0 && sink_mask != nullptr) atomicOr(sink_mask, 1u << (unsigned)pos);
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum_sq = fmaf(rot[i], rot[i], sum_sq);
    const float norm_sq = warp_sum(sum_sq);
    const float inv_sigma = norm_sq > 2.56e-22f ? rsqrtf(norm_sq * (1.0f / 256.0f)) : 0.0f;

    const uint8_t b0 = s4d_encode4(rot[0] * inv_sigma, rot[1] * inv_sigma, rot[2] * inv_sigma, rot[3] * inv_sigma);
    const uint8_t b1 = s4d_encode4(rot[4] * inv_sigma, rot[5] * inv_sigma, rot[6] * inv_sigma, rot[7] * inv_sigma);
    reinterpret_cast<uint16_t*>(qs)[lane] = (uint16_t)b0 | ((uint16_t)b1 << 8);

    float dot_xc = 0.0f, dot_cc = 0.0f;
    const uint8_t bs[2] = {b0, b1};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t sh = bs[g] & 15u;
        const uint32_t sg = bs[g] >> 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float mag = kS4dShapes16[sh][j];
            const float cv = ((sg >> j) & 1u) ? -mag : mag;
            dot_xc = fmaf(rot[g * 4 + j], cv, dot_xc);
            if constexpr (!IS_KEY) dot_cc = fmaf(cv, cv, dot_cc);
        }
    }
    const float g_xc = warp_sum(dot_xc);
    float scale = 0.0f;
    if constexpr (IS_KEY) {
        scale = erasure_zeroing_key_scale(norm_sq, g_xc);
    } else {
        const float g_cc = warp_sum(dot_cc);
        scale = erasure_zeroing_value_scale(g_xc, g_cc);
    }
    if (lane == 0) *scale_out = __half_as_ushort(__float2half(scale));
}

// S4D-2b++ cosine-optimal radial-scale search (5-point gain grid + 2 OLS steps, 0 spills, wire-identical).
template <bool IS_KEY>
__device__ __forceinline__ void quant_row_s4d_2b_pp_rotated(const float (&rot)[8], int lane, uint8_t* qs,
                                                            uint16_t* scale_out, int pos, uint16_t* sink_fp16,
                                                            uint32_t* sink_mask) {
    if (pos >= 0 && pos < kNumSinks && sink_fp16 != nullptr) {
        uint16_t* srow = sink_fp16 + (size_t)pos * kHeadDim + lane * 8;
        uint4 s4;
        uint32_t* sp = reinterpret_cast<uint32_t*>(&s4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __floats2half2_rn(rot[2 * i], rot[2 * i + 1]);
            sp[i] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(srow) = s4;
        if (lane == 0 && sink_mask != nullptr) atomicOr(sink_mask, 1u << (unsigned)pos);
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum_sq = fmaf(rot[i], rot[i], sum_sq);
    const float norm_sq = warp_sum(sum_sq);
    if (!(norm_sq > 2.56e-22f)) {
        reinterpret_cast<uint16_t*>(qs)[lane] = 0u;
        if (lane == 0) *scale_out = 0u;
        return;
    }
    const float inv_sigma = rsqrtf(norm_sq * (1.0f / 256.0f));
    uint16_t best_packed = 0u;
    float best_score = -1.0f;
    float best_xc = 0.0f;
    float best_cc = 0.0f;

    auto eval_inv_scale = [&](float inv_s) {
        const uint8_t b0 = s4d_encode4(rot[0] * inv_s, rot[1] * inv_s, rot[2] * inv_s, rot[3] * inv_s);
        const uint8_t b1 = s4d_encode4(rot[4] * inv_s, rot[5] * inv_s, rot[6] * inv_s, rot[7] * inv_s);
        const uint32_t sh0 = b0 & 15u, sg0 = b0 >> 4;
        const uint32_t sh1 = b1 & 15u, sg1 = b1 >> 4;
        float dot_xc = 0.0f, dot_cc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = kS4dShapes16[sh0][j];
            const float c0 = ((sg0 >> j) & 1u) ? -m0 : m0;
            dot_xc = fmaf(rot[j], c0, dot_xc);
            dot_cc = fmaf(c0, c0, dot_cc);
            const float m1 = kS4dShapes16[sh1][j];
            const float c1 = ((sg1 >> j) & 1u) ? -m1 : m1;
            dot_xc = fmaf(rot[4 + j], c1, dot_xc);
            dot_cc = fmaf(c1, c1, dot_cc);
        }
        const float g_xc = warp_sum(dot_xc);
        const float g_cc = warp_sum(dot_cc);
        const float score = (g_xc > 0.0f && g_cc > 1e-12f) ? ((g_xc * g_xc) / g_cc) : 0.0f;
        if (score > best_score) {
            best_score = score;
            best_packed = (uint16_t)b0 | ((uint16_t)b1 << 8);
            best_xc = g_xc;
            best_cc = g_cc;
        }
    };

    constexpr float kInvGainGrid[5] = { 1.0f / 0.85f, 1.0f / 0.93f, 1.0f, 1.0f / 1.08f, 1.0f / 1.18f };
#pragma unroll 1
    for (int g = 0; g < 5; ++g) eval_inv_scale(inv_sigma * kInvGainGrid[g]);
#pragma unroll 1
    for (int step = 0; step < 2; ++step) {
        const float raw_lam = (best_cc > 1e-12f) ? ((best_xc * inv_sigma) / best_cc) : 1.0f;
        const float lam_opt = fminf(fmaxf(raw_lam, 0.25f), 4.0f);
        eval_inv_scale(inv_sigma / lam_opt);
    }

    reinterpret_cast<uint16_t*>(qs)[lane] = best_packed;
    const float scale = IS_KEY ? erasure_zeroing_key_scale(norm_sq, best_xc)
                               : erasure_zeroing_value_scale(best_xc, best_cc);
    if (lane == 0) *scale_out = __half_as_ushort(__float2half(scale));
}

}  // namespace tf_kv_manifold
