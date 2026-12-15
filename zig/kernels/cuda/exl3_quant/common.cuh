// Shared EXL3 quantizer ABI structs, exact codebook math, warp reductions, and bit-packing helpers.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct TfExl3qFwhtArgs {
    uint32_t k;          // Number of rows (multiple of 128 for tf_exl3q_fwht_cols).
    uint32_t n;          // Number of columns (multiple of 128 for tf_exl3q_fwht_rows), row stride in floats.
    uint32_t scale_mode; // 0 = none, 1 = pre-mul, 2 = pre-div, 3 = post-mul.
    uint32_t _pad;
};

struct TfExl3qViterbiArgs {
    uint32_t n;               // Full matrix column count N (row stride of w_in and w_hat).
    uint32_t strip_row;       // Strip start row in w_in, or 0xFFFFFFFFu for multi-strip linear indexing.
    uint32_t hat_row;         // Starting row offset in w_hat (ignored in multi-strip mode).
    uint32_t tile_n_start;    // First 16-col tile index in single-strip mode.
    uint32_t batch_tiles;     // Number of tiles in this dispatch (1 CTA per tile).
    uint32_t halves;          // Width.halves in 2..16 (odd 3, 5, 7 for mul1 half-bit widths).
    uint32_t q_stride;        // Unpacked predecessor count per step.
    uint32_t trellis_base;    // Starting flat tile index in trellis_out.
    uint32_t write_deq;       // Non-zero to scatter dequantized FP32 values into w_hat.
    uint32_t codebook;        // 0 = inst3, 1 = mcg, 2 = mul1.
    uint32_t pred_pack_shift; // 2 = 2-bit (max_k <= 2), 1 = 4-bit (max_k <= 4), 0 = 8-bit (max_k > 4).
    uint32_t _pad2;
};

struct TfExl3qLdlqArgs {
    uint32_t k;         // Full K dimension (row stride of U and A).
    uint32_t n;         // Full N dimension (row stride of T, W_orig, W_hat, B, C).
    uint32_t block_k;   // Current strip/superblock start row (multiple of 16 or 128).
    uint32_t hat_row;   // Row offset in w_hat (block_k for full [K, N]).
    uint32_t row_start; // First row to update in [row_start, block_k).
    uint32_t _pad[3];
};

static_assert(sizeof(TfExl3qFwhtArgs) == 16, "TfExl3qFwhtArgs ABI size mismatch");
static_assert(sizeof(TfExl3qViterbiArgs) == 48, "TfExl3qViterbiArgs ABI size mismatch");
static_assert(sizeof(TfExl3qLdlqArgs) == 32, "TfExl3qLdlqArgs ABI size mismatch");

static constexpr uint16_t TF_EXL3Q_HALF_INF = 0x7C00u;
static constexpr float TF_EXL3Q_INF = 1.0e38f;
static constexpr float TF_EXL3Q_INV_SQRT128 = 0.08838834764831845f;

__device__ __forceinline__ float tf_exl3q_clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ half tf_exl3q_h_inf() { return __ushort_as_half(TF_EXL3Q_HALF_INF); }
__device__ __forceinline__ half tf_exl3q_h_zero() { return __ushort_as_half(0x0000u); }

__device__ __forceinline__ half tf_exl3q_h_from_nonneg(float v) {
    return __float2half_rn(fmaxf(v, 0.0f));
}

// Non-negative IEEE-754 FP16 min/max via unsigned 16-bit comparison (exact for [0, +Inf]).
__device__ __forceinline__ half tf_exl3q_h_min_nn(half a, half b) {
    const uint16_t ua = __half_as_ushort(a);
    const uint16_t ub = __half_as_ushort(b);
    return __ushort_as_half(ua < ub ? ua : ub);
}

__device__ __forceinline__ bool tf_exl3q_h_lt_nn(half a, half b) {
    return __half_as_ushort(a) < __half_as_ushort(b);
}

__device__ __forceinline__ bool tf_exl3q_h_is_inf(half a) {
    return __half_as_ushort(a) >= TF_EXL3Q_HALF_INF;
}

__device__ __forceinline__ half tf_exl3q_h_sub_pos(half raw, half prev) {
    if (tf_exl3q_h_is_inf(raw)) return tf_exl3q_h_inf();
    const float d = __half2float(raw) - __half2float(prev);
    return __float2half_rn(d > 0.0f ? d : 0.0f);
}

__device__ __forceinline__ half tf_exl3q_h_clamp_cost(half raw, half ob) {
    if (tf_exl3q_h_is_inf(raw)) return tf_exl3q_h_inf();
    const float v = __half2float(raw) - __half2float(ob);
    return __float2half_rn(tf_exl3q_clampf(v, 0.0f, 60000.0f));
}

// Exact EXL3 codebook arithmetic with a single FP16 round per state, bit-identical to exl3_format.zig.
template <uint32_t Cb>
__device__ __forceinline__ half tf_exl3q_value_cb(uint16_t state) {
    uint32_t x = static_cast<uint32_t>(state) * (Cb == 2u ? 0x83DCD12Du : Cb == 1u ? 0xCBAC1FEDu : 89226354u);
    if constexpr (Cb == 2u) {
        const uint32_t h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
        const float sc = __half2float(__ushort_as_half(0x1EEEu));
        const float off = __half2float(__ushort_as_half(0xC931u));
        return __float2half_rn(fmaf(static_cast<float>(h), sc, off));
    } else {
        if constexpr (Cb == 0u) x += 64248484u;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        return __float2half_rn(__half2float(__ushort_as_half(static_cast<uint16_t>(x))) +
                               __half2float(__ushort_as_half(static_cast<uint16_t>(x >> 16))));
    }
}

__device__ __forceinline__ half tf_exl3q_value(uint16_t state, uint32_t codebook) {
    if (codebook == 2u) return tf_exl3q_value_cb<2u>(state);
    if (codebook == 1u) return tf_exl3q_value_cb<1u>(state);
    return tf_exl3q_value_cb<0u>(state);
}

__device__ __forceinline__ uint32_t tf_exl3q_step_bits(uint32_t halves, uint32_t p) {
    return (halves & 1u) ? (((halves - 1u) >> 1) + (p & 1u)) : (halves >> 1);
}

__device__ __forceinline__ uint32_t tf_exl3q_cost_idx(uint32_t s12) {
    return s12 + (s12 >> 8);
}

// Warp-level butterfly minimum for FP32 (32 lanes active).
__device__ __forceinline__ float tf_exl3q_warp_min_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

// Warp-level butterfly minimum for uint32_t (32 lanes active).
__device__ __forceinline__ uint32_t tf_exl3q_warp_min_u32(uint32_t v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (o < v) ? o : v;
    }
    return v;
}

// Warp-level deterministic argmin (smallest index wins ties).
__device__ __forceinline__ void tf_exl3q_warp_argmin(float& val, uint32_t& idx) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
        if (ov < val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

// Lane l holds indices l, l+32, l+64, l+96; exact 7-stage Sylvester butterfly matching Metal/Zig.
__device__ __forceinline__ void tf_exl3q_hadamard(float (&v)[4], uint32_t lane) {
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], static_cast<int>(d));
            v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
        }
    }
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b;
    v[1] = a - b;
    v[2] = c + d;
    v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g;
    v[1] = f + h;
    v[2] = e - g;
    v[3] = f - h;
}

// Packs per-lane best_u into sub-byte or byte pred_row across the warp.
__device__ __forceinline__ void tf_exl3q_store_pred(
    uint8_t* pred_row, uint32_t q_base, uint32_t lane, uint32_t best_u, uint32_t pred_pack_shift) {
    if (pred_pack_shift == 2u) {
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, best_u, 1u);
        const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, best_u, 2u);
        const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, best_u, 3u);
        if ((lane & 3u) == 0u) {
            const uint32_t packed = (best_u & 3u) | ((u1 & 3u) << 2) | ((u2 & 3u) << 4) | ((u3 & 3u) << 6);
            pred_row[(q_base + lane) >> 2] = static_cast<uint8_t>(packed);
        }
    } else if (pred_pack_shift == 1u) {
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, best_u, 1u);
        if ((lane & 1u) == 0u) {
            pred_row[(q_base + lane) >> 1] = static_cast<uint8_t>((best_u & 0xFu) | ((u1 & 0xFu) << 4));
        }
    } else {
        pred_row[q_base + lane] = static_cast<uint8_t>(best_u);
    }
}

__device__ __forceinline__ void tf_exl3q_fast_store_pred(
    uint8_t* pred_row, uint32_t s_base, uint32_t lane, uint32_t best_u, uint32_t pred_pack_shift) {
    if (pred_pack_shift == 2u) {
        uint32_t p2 = (best_u & 3u) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1u) & 3u) << 2);
        uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2u) << 4);
        uint32_t p8 = p4 | (__shfl_down_sync(0xFFFFFFFFu, p4, 4u) << 8);
        uint32_t p16 = p8 | (__shfl_down_sync(0xFFFFFFFFu, p8, 8u) << 16);
        if ((lane & 15u) == 0u) reinterpret_cast<uint32_t*>(pred_row)[(s_base + lane) >> 4] = p16;
    } else if (pred_pack_shift == 1u) {
        uint32_t p2 = (best_u & 0xFu) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1u) & 0xFu) << 4);
        uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2u) << 8);
        uint32_t p8 = p4 | (__shfl_down_sync(0xFFFFFFFFu, p4, 4u) << 16);
        if ((lane & 7u) == 0u) reinterpret_cast<uint32_t*>(pred_row)[(s_base + lane) >> 3] = p8;
    } else {
        uint32_t p2 = (best_u & 0xFFu) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1u) & 0xFFu) << 8);
        uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2u) << 16);
        if ((lane & 3u) == 0u) reinterpret_cast<uint32_t*>(pred_row)[(s_base + lane) >> 2] = p4;
    }
}

__device__ __forceinline__ void tf_exl3q_tile_coords(
    const TfExl3qViterbiArgs& a, uint32_t tg, uint32_t& trellis_idx,
    uint32_t& row_base, uint32_t& hat_row_base, uint32_t& col_base) {
    trellis_idx = a.trellis_base + tg;
    if (a.strip_row == 0xFFFFFFFFu) {
        const uint32_t tiles_n = a.n >> 4;
        const uint32_t tk = trellis_idx / tiles_n;
        const uint32_t tn = trellis_idx - tk * tiles_n;
        row_base = tk << 4;
        hat_row_base = row_base;
        col_base = tn << 4;
    } else {
        row_base = a.strip_row;
        hat_row_base = a.hat_row;
        col_base = (a.tile_n_start + tg) << 4;
    }
}

__device__ __forceinline__ uint16_t tf_exl3q_ring_state(const uint32_t* words32, uint32_t tid, uint32_t halves) {
    const uint32_t ring = 128u * halves;
    const uint32_t end = ((tid + 1u) * halves - ((halves & 1u) ? ((tid + 1u) & 1u) : 0u)) >> 1;
    const uint32_t start = (end + ring - 16u) % ring;
    const uint32_t wi = start >> 5;
    const uint32_t off = start & 31u;
    const uint32_t lo = words32[wi];
    if (off <= 16u) return static_cast<uint16_t>(lo >> (16u - off));
    const uint32_t hi = words32[(wi + 1u) % (halves * 4u)];
    return static_cast<uint16_t>((lo << (off - 16u)) | (hi >> (48u - off)));
}
