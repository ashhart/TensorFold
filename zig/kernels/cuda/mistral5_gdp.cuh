// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) Gated DeltaProduct (GDP-3, num_householder...
#pragma once

#include <cstdint>
#include <cuda_bf16.h>

namespace tf_ml5_gdp {

constexpr int DK = 128;
constexpr int DV = 64;
constexpr int NH = 3;
constexpr int CONV_K = 4;
constexpr int CONV_HIST = 3;
constexpr int V_BLOCKS = DV / 8;         // 8 warps (CTAs) per head in 1-warp decode -> 320 CTAs for H = 40
constexpr int WY_BT = 16;                // tokens per WY chunk
constexpr int WY_M = WY_BT * NH;         // 48 Householder steps per WY chunk (exact multiple of 16)
constexpr int WY_V_BLOCKS = DV / 16;     // 4 CTAs per head in WY scan -> 160 CTAs for H = 40
constexpr int MAX_RECORD_W = 16;         // max speculative verify window tokens (MTP3 uses 4)
constexpr float Q_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float L2_EPS = 1e-6f;
constexpr float FLASH_DECAY_LOWER_BOUND = -20.0f;

// Packed multi-sequence descriptor for chunked prefill (supports 450K+ total context via chunk streaming).
struct GdpPackedSeqDesc {
    int64_t token_offset;   // start row in chunk's activation buffer
    int32_t token_length;   // number of tokens in this chunk for this sequence
    int32_t active_slot;    // state pool slot id
    int32_t cold_start;     // 1: start from zero state, 0: continue from pool[active_slot]
    int32_t reserved;
};

// Non-mutating verify-record buffers for MTP3 speculative decode & per-update rollback. Layouts (for batch B, L GDP...
struct GdpVerifyRecords {
    __nv_bfloat16* conv;
    __nv_bfloat16* key;
    __nv_bfloat16* value;
    float* gate;
    int32_t max_w;
    int32_t num_layers;
};

// Bounded O(chunk_len) workspace for Chunked WY Tensor-Core prefill (reused across all 40 layers & 450K chunks). For...
struct GdpWyWorkspace {
    float* W;
    float* U;
    float* K_dec;
    float* Q_dec;
    float* M_qk;
    float* decay_end;
};

// C ABI args for gating (softplus decay with lower_bound = -20.0f + FP32 beta sigmoid).
struct GdpGatingArgs {
    const void* decay_logits;  // [T, decay_ld] bf16 or fp32
    const void* beta_logits;   // [T, beta_ld] bf16 or fp32, [H, 3] packed per token
    const float* a_log;        // [H] fp32
    const float* dt_bias;      // [H] fp32
    float* g_out;              // [T, H] fp32
    float* beta_out;           // [T, H * 3] fp32
    int64_t num_tokens;
    int32_t decay_ld;
    int32_t beta_ld;
    int32_t heads;             // 40
    int32_t input_dtype;       // 0: fp32, 1: bf16
    float lower_bound;         // -20.0f for Flash-422B
};

// C ABI args for Mamba2 gated RMSNorm (group_size=64, norm_before_gate=false, silu, eps=1e-5).
struct GdpOutNormArgs {
    const __nv_bfloat16* core;   // [T, H * 64]
    const __nv_bfloat16* z;      // [T, z_ld] (offset already at gate slice)
    const void* norm_w;          // [H * 64] fp32 or bf16
    __nv_bfloat16* out;          // [T, H * 64]
    int64_t num_tokens;
    int32_t z_ld;
    int32_t heads;               // 40
    int32_t weight_dtype;        // 0: fp32, 1: bf16
    float eps;                   // 1e-5f
};

}  // namespace tf_ml5_gdp
