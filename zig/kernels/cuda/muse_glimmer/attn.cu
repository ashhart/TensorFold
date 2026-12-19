// Muse Glimmer GQA decode and verify attention with sliding/full KV and fused sigmoid gate.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"

namespace mg_attn {

using tf_common::warp_sum;
using tf_glue::tf_exp;
using tf_glue::tf_sigmoid;

constexpr int kHeadDim = 128;
constexpr int kPerLane = kHeadDim / 32;

__device__ __forceinline__ float load16(const uint16_t* p, int64_t idx, int is_fp16) {
    const uint16_t raw = p[idx];
    return is_fp16 ? __half2float(__ushort_as_half(raw))
                   : __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ uint16_t store16(float v, int is_fp16) {
    return is_fp16 ? __half_as_ushort(__float2half_rn(v))
                   : __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

}  // namespace mg_attn

// One warp per (row, query head): 64-bit sliding/full KV offsets, FP32 softmax, sigmoid output gate.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_decode_gated(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
                       const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
                       uint16_t* __restrict__ out, const int64_t* __restrict__ positions,
                       int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                       float sm_scale, int is_fp16) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int q_head = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp_in_block;
    const int64_t row = blockIdx.y;
    if (q_head >= q_heads) return;
    const int group = q_heads / kv_heads;
    const int kv_head = q_head / group;
    const int64_t pos = positions[row];
    const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * mg_attn::kHeadDim;
    if (pos < 0 || (ring_window > 0 && kv_slots <= 0)) {
#pragma unroll
        for (int j = 0; j < mg_attn::kPerLane; ++j) out[q_base + lane + j * 32] = 0;
        return;
    }
    const int64_t start = (ring_window > 0 && pos >= static_cast<int64_t>(ring_window))
                              ? (pos - static_cast<int64_t>(ring_window) + 1)
                              : 0;
    float q_reg[mg_attn::kPerLane];
#pragma unroll
    for (int j = 0; j < mg_attn::kPerLane; ++j) {
        q_reg[j] = mg_attn::load16(q, q_base + lane + j * 32, is_fp16);
    }
    float acc[mg_attn::kPerLane];
#pragma unroll
    for (int j = 0; j < mg_attn::kPerLane; ++j) acc[j] = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * mg_attn::kHeadDim;
    const int64_t kv_head_off = static_cast<int64_t>(kv_head) * mg_attn::kHeadDim;
    for (int64_t t = start; t <= pos; ++t) {
        const int64_t slot = ring_window > 0 ? (t % kv_slots) : t;
        if (slot < 0 || slot >= kv_slots) continue;
        const int64_t kv_base = slot * kv_row_stride + kv_head_off;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < mg_attn::kPerLane; ++j) {
            const float kv = mg_attn::load16(k_cache, kv_base + lane + j * 32, is_fp16);
            dot = __fmaf_rn(q_reg[j], kv, dot);
        }
        const float score = __fmul_rn(mg_attn::warp_sum(dot), sm_scale);
        const float new_max = fmaxf(running_max, score);
        const float alpha = running_sum > 0.0f ? mg_attn::tf_exp(__fsub_rn(running_max, new_max)) : 0.0f;
        const float weight = mg_attn::tf_exp(__fsub_rn(score, new_max));
        running_sum = __fmaf_rn(running_sum, alpha, weight);
        running_max = new_max;
#pragma unroll
        for (int j = 0; j < mg_attn::kPerLane; ++j) {
            const float vv = mg_attn::load16(v_cache, kv_base + lane + j * 32, is_fp16);
            acc[j] = __fmaf_rn(acc[j], alpha, __fmul_rn(weight, vv));
        }
    }
    const float inv_sum = running_sum > 0.0f ? __fdiv_rn(1.0f, running_sum) : 0.0f;
#pragma unroll
    for (int j = 0; j < mg_attn::kPerLane; ++j) {
        const int d = lane + j * 32;
        const float att = __fmul_rn(acc[j], inv_sum);
        const float g = gate ? mg_attn::tf_sigmoid(mg_attn::load16(gate, q_base + d, is_fp16)) : 1.0f;
        out[q_base + d] = mg_attn::store16(__fmul_rn(att, g), is_fp16);
    }
}
