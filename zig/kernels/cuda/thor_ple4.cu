// AGX Thor (sm_110a) GPU-Resident 4-Bit Layer-1 PLE N-gram Gather Kernels:
//   1. Gaussian Lloyd-Max (`q4_ple_4bit_tp1.bin`, 160,003,584 rows x 64B + optional FP8 E4M3 row scales).
//   2. EXL3 K=4 mul1 N-gram Trellis (`ngram_embedding.safetensors`, 160,003,584 rows x 66B + [16, 128] FP16 head_bias).
// Computes exact `_shift_right_ignore_eos` 3-gram XOR hash, dequantization to BF16 `ple_emb [M, 2048]`,
// and optional exact 32-element binary-tree warp sums into FP32 `ple_xs [M, 64]`.
// 100% CUDA-graph capturable, zero CPU stalls, zero stack/local spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <string.h>

namespace tf_thor_ple4 {

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ __half u16_to_half(uint16_t bits) {
    __half_raw hr;
    hr.x = bits;
    __half h;
    memcpy(&h, &hr, sizeof(h));
    return h;
}

__device__ __forceinline__ int64_t hash_row_3gram(
    int32_t cur,
    int32_t p1,
    int32_t p2,
    int64_t eos_id,
    int h,
    const int64_t* __restrict__ layer_multipliers,
    const int64_t* __restrict__ head_vocab_sizes,
    const int64_t* __restrict__ head_offsets,
    int64_t total_rows
) {
    const int64_t t0_s = static_cast<int64_t>(cur);
    const int64_t t1_s = static_cast<int64_t>(p1);
    const int64_t t2_s = (t1_s == eos_id || static_cast<int64_t>(p2) == eos_id)
                             ? eos_id
                             : static_cast<int64_t>(p2);

    // Unsigned two's-complement wraparound multiply matching Zig `*%` identically.
    const uint64_t m0 = static_cast<uint64_t>(__ldg(layer_multipliers + 0));
    const uint64_t m1 = static_cast<uint64_t>(__ldg(layer_multipliers + 1));
    uint64_t mixed_u = (static_cast<uint64_t>(t0_s) * m0) ^ (static_cast<uint64_t>(t1_s) * m1);
    if (h >= 8) {
        const uint64_t m2 = static_cast<uint64_t>(__ldg(layer_multipliers + 2));
        mixed_u ^= (static_cast<uint64_t>(t2_s) * m2);
    }

    const int64_t mixed = static_cast<int64_t>(mixed_u);
    const int64_t vsz = __ldg(head_vocab_sizes + h);
    int64_t rem = mixed % vsz;
    if (rem < 0) rem += vsz;
    int64_t row = rem + __ldg(head_offsets + h);
    if (row < 0 || row >= total_rows) row = 0;
    return row;
}

__device__ __forceinline__ void dequant_and_store(
    int t,
    int h,
    int d,
    int64_t row,
    const uint8_t* __restrict__ ngram_q4,
    const uint8_t* __restrict__ ngram_q4_rs,
    const float* __restrict__ s_lut,
    float row_scale_mult,
    __nv_bfloat16* __restrict__ ple_emb_out,
    float* __restrict__ ple_xs_out
) {
    const uint8_t packed = __ldg(ngram_q4 + row * 64 + (d >> 1));
    const uint8_t q = (d & 1) ? (packed >> 4) : (packed & 0x0Fu);
    float val = s_lut[q];
    if (ngram_q4_rs) {
        val *= decode_fp8_e4m3(__ldg(ngram_q4_rs + row)) * row_scale_mult;
    }
    const __nv_bfloat16 bf = __float2bfloat16_rn(val);
    ple_emb_out[static_cast<int64_t>(t) * 2048 + h * 128 + d] = bf;

    if (ple_xs_out) {
        // Exact 32-element binary-tree sum matching cuda_ple.zig:sumGroups.
        float s = __bfloat162float(bf);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if ((d & 31) == 0) {
            ple_xs_out[static_cast<int64_t>(t) * 64 + h * 4 + (d >> 5)] = s;
        }
    }
}

__device__ __forceinline__ void dequant_exl3_and_store(
    int t,
    int h,
    int d,
    int64_t row,
    const uint16_t* __restrict__ ngram_trellis, // [total_rows, 33]
    const uint16_t* __restrict__ head_bias,     // [16, 128] fp16 bits
    __nv_bfloat16* __restrict__ ple_emb_out,
    float* __restrict__ ple_xs_out
) {
    __shared__ uint16_t s_row[33];
    if (d < 33) {
        s_row[d] = __ldg(ngram_trellis + row * 33 + d);
    }
    __syncthreads();

    const int p0 = d;
    const int p1 = (d - 1) & 127;
    const int p2 = (d - 2) & 127;
    const int p3 = (d - 3) & 127;
    const uint32_t sym0 = (static_cast<uint32_t>(s_row[1 + (p0 >> 2)]) >> ((p0 & 3) * 4)) & 0xFu;
    const uint32_t sym1 = (static_cast<uint32_t>(s_row[1 + (p1 >> 2)]) >> ((p1 & 3) * 4)) & 0xFu;
    const uint32_t sym2 = (static_cast<uint32_t>(s_row[1 + (p2 >> 2)]) >> ((p2 & 3) * 4)) & 0xFu;
    const uint32_t sym3 = (static_cast<uint32_t>(s_row[1 + (p3 >> 2)]) >> ((p3 & 3) * 4)) & 0xFu;
    const uint32_t state = sym0 | (sym1 << 4) | (sym2 << 8) | (sym3 << 12);

    const uint32_t prod = state * 0x83DCD12Du;
    const uint32_t bsum =
        (prod & 0xFFu) + ((prod >> 8) & 0xFFu) + ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu);
    const float k_inv = __half2float(u16_to_half(0x1EEEu));
    const float k_bias = __half2float(u16_to_half(0xC931u));
    const float h_f = static_cast<float>(1024u + bsum);
    const __half cb_h = __float2half_rn(__fadd_rn(__fmul_rn(h_f, k_inv), k_bias));
    const float scale = __half2float(u16_to_half(s_row[0]));
    const float bias = __half2float(u16_to_half(__ldg(head_bias + h * 128 + d)));
    const float val = __fadd_rn(__fmul_rn(__half2float(cb_h), scale), bias);
    const __nv_bfloat16 bf = __float2bfloat16_rn(val);
    ple_emb_out[static_cast<int64_t>(t) * 2048 + h * 128 + d] = bf;

    if (ple_xs_out) {
        // Exact 32-element binary-tree sum matching cuda_ple.zig:sumGroups.
        float s = __bfloat162float(bf);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if ((d & 31) == 0) {
            ple_xs_out[static_cast<int64_t>(t) * 64 + h * 4 + (d >> 5)] = s;
        }
    }
}

}  // namespace tf_thor_ple4

// Single-sequence on-stream 4-bit PLE gather from device token IDs.
// Grid: dim3(M, 16, 1), Block: dim3(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_thor_ple4_gather_tokens(
    const int32_t* __restrict__ tok_ids,           // [M]
    const int32_t* __restrict__ d_prev_toks,       // nullable [2] = {tok_{pos-2}, tok_{pos-1}}
    int32_t prev2,                                 // fallback tok_{pos-2} when d_prev_toks == nullptr
    int32_t prev1,                                 // fallback tok_{pos-1} when d_prev_toks == nullptr
    int64_t eos_id,                                // 248044
    const int64_t* __restrict__ layer_multipliers, // [3]
    const int64_t* __restrict__ head_vocab_sizes,  // [16]
    const int64_t* __restrict__ head_offsets,      // [16]
    int64_t total_rows,                            // 160,003,584
    const uint8_t* __restrict__ ngram_q4,          // [total_rows, 64]
    const uint8_t* __restrict__ ngram_q4_rs,       // nullable [total_rows] FP8 E4M3
    const float* __restrict__ ngram_lut16,         // [16] FP32 Lloyd-Max LUT
    float row_scale_mult,
    __nv_bfloat16* __restrict__ ple_emb_out,       // [M, 2048]
    float* __restrict__ ple_xs_out,                // nullable [M, 64]
    int32_t M
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= M || h >= 16) return;

    __shared__ float s_lut[16];
    if (d < 16) s_lut[d] = __ldg(ngram_lut16 + d);
    __syncthreads();

    const int32_t h_p2 = d_prev_toks ? __ldg(d_prev_toks + 0) : prev2;
    const int32_t h_p1 = d_prev_toks ? __ldg(d_prev_toks + 1) : prev1;
    const int32_t cur = __ldg(tok_ids + t);
    const int32_t p1 = (t >= 1) ? __ldg(tok_ids + t - 1) : h_p1;
    const int32_t p2 = (t >= 2) ? __ldg(tok_ids + t - 2) : ((t == 1) ? h_p1 : h_p2);

    const int64_t row = tf_thor_ple4::hash_row_3gram(
        cur, p1, p2, eos_id, h,
        layer_multipliers, head_vocab_sizes, head_offsets, total_rows);

    tf_thor_ple4::dequant_and_store(
        t, h, d, row, ngram_q4, ngram_q4_rs, s_lut, row_scale_mult, ple_emb_out, ple_xs_out);
}

// Pre-hashed 4-bit PLE gather from device row IDs [M * 16] (supports arbitrary multi-lane / tree histories).
// Grid: dim3(M, 16, 1), Block: dim3(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_thor_ple4_gather_rows(
    const int64_t* __restrict__ row_ids,           // [M * 16]
    int64_t total_rows,                            // 160,003,584
    const uint8_t* __restrict__ ngram_q4,          // [total_rows, 64]
    const uint8_t* __restrict__ ngram_q4_rs,       // nullable [total_rows] FP8 E4M3
    const float* __restrict__ ngram_lut16,         // [16] FP32 Lloyd-Max LUT
    float row_scale_mult,
    __nv_bfloat16* __restrict__ ple_emb_out,       // [M, 2048]
    float* __restrict__ ple_xs_out,                // nullable [M, 64]
    int32_t M
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= M || h >= 16) return;

    __shared__ float s_lut[16];
    if (d < 16) s_lut[d] = __ldg(ngram_lut16 + d);
    __syncthreads();

    int64_t row = __ldg(row_ids + static_cast<int64_t>(t) * 16 + h);
    if (row < 0 || row >= total_rows) row = 0;

    tf_thor_ple4::dequant_and_store(
        t, h, d, row, ngram_q4, ngram_q4_rs, s_lut, row_scale_mult, ple_emb_out, ple_xs_out);
}

// Multi-lane on-stream 4-bit PLE gather from device token IDs + per-lane history table (100% CUDA-graphable).
// Grid: dim3(M, 16, 1), Block: dim3(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_thor_ple4_gather_lanes(
    const int32_t* __restrict__ tok_ids,           // [M]
    const int32_t* __restrict__ lane_of_row,       // [M] lane index per row
    const int32_t* __restrict__ row_in_lane,       // [M] 0-based index within its lane
    const int32_t* __restrict__ lane_prev,         // [num_lanes * 2] = {p2, p1} per lane
    int64_t eos_id,                                // 248044
    const int64_t* __restrict__ layer_multipliers, // [3]
    const int64_t* __restrict__ head_vocab_sizes,  // [16]
    const int64_t* __restrict__ head_offsets,      // [16]
    int64_t total_rows,                            // 160,003,584
    const uint8_t* __restrict__ ngram_q4,          // [total_rows, 64]
    const uint8_t* __restrict__ ngram_q4_rs,       // nullable [total_rows] FP8 E4M3
    const float* __restrict__ ngram_lut16,         // [16] FP32 Lloyd-Max LUT
    float row_scale_mult,
    __nv_bfloat16* __restrict__ ple_emb_out,       // [M, 2048]
    float* __restrict__ ple_xs_out,                // nullable [M, 64]
    int32_t M
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= M || h >= 16) return;

    __shared__ float s_lut[16];
    if (d < 16) s_lut[d] = __ldg(ngram_lut16 + d);
    __syncthreads();

    const int32_t lane = __ldg(lane_of_row + t);
    const int32_t rl = __ldg(row_in_lane + t);
    const int32_t h_p2 = __ldg(lane_prev + lane * 2 + 0);
    const int32_t h_p1 = __ldg(lane_prev + lane * 2 + 1);
    const int32_t cur = __ldg(tok_ids + t);
    const int32_t p1 = (rl >= 1) ? __ldg(tok_ids + t - 1) : h_p1;
    const int32_t p2 = (rl >= 2) ? __ldg(tok_ids + t - 2) : ((rl == 1) ? h_p1 : h_p2);

    const int64_t row = tf_thor_ple4::hash_row_3gram(
        cur, p1, p2, eos_id, h,
        layer_multipliers, head_vocab_sizes, head_offsets, total_rows);

    tf_thor_ple4::dequant_and_store(
        t, h, d, row, ngram_q4, ngram_q4_rs, s_lut, row_scale_mult, ple_emb_out, ple_xs_out);
}

// ---- EXL3 K=4 mul1 N-gram Trellis PLE4 (`exl3_ngram_trellis`, 66 B/row + [16, 128] FP16 head_bias) ----

// Single-sequence on-stream EXL3 mul1 PLE gather from device token IDs.
// Grid: dim3(M, 16, 1), Block: dim3(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_thor_ple4_exl3_gather_tokens(
    const int32_t* __restrict__ tok_ids,           // [M]
    const int32_t* __restrict__ d_prev_toks,       // nullable [2] = {tok_{pos-2}, tok_{pos-1}}
    int32_t prev2,
    int32_t prev1,
    int64_t eos_id,
    const int64_t* __restrict__ layer_multipliers, // [3]
    const int64_t* __restrict__ head_vocab_sizes,  // [16]
    const int64_t* __restrict__ head_offsets,      // [16]
    int64_t total_rows,
    const uint16_t* __restrict__ ngram_trellis,    // [total_rows, 33]
    const uint16_t* __restrict__ head_bias,        // [16, 128] fp16 bits
    __nv_bfloat16* __restrict__ ple_emb_out,       // [M, 2048]
    float* __restrict__ ple_xs_out,                // nullable [M, 64]
    int32_t M
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= M || h >= 16) return;

    const int32_t h_p2 = d_prev_toks ? __ldg(d_prev_toks + 0) : prev2;
    const int32_t h_p1 = d_prev_toks ? __ldg(d_prev_toks + 1) : prev1;
    const int32_t cur = __ldg(tok_ids + t);
    const int32_t p1 = (t >= 1) ? __ldg(tok_ids + t - 1) : h_p1;
    const int32_t p2 = (t >= 2) ? __ldg(tok_ids + t - 2) : ((t == 1) ? h_p1 : h_p2);

    const int64_t row = tf_thor_ple4::hash_row_3gram(
        cur, p1, p2, eos_id, h,
        layer_multipliers, head_vocab_sizes, head_offsets, total_rows);

    tf_thor_ple4::dequant_exl3_and_store(
        t, h, d, row, ngram_trellis, head_bias, ple_emb_out, ple_xs_out);
}

// Pre-hashed EXL3 mul1 PLE gather from device row IDs [M * 16].
// Grid: dim3(M, 16, 1), Block: dim3(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_thor_ple4_exl3_gather_rows(
    const int64_t* __restrict__ row_ids,           // [M * 16]
    int64_t total_rows,
    const uint16_t* __restrict__ ngram_trellis,    // [total_rows, 33]
    const uint16_t* __restrict__ head_bias,        // [16, 128] fp16 bits
    __nv_bfloat16* __restrict__ ple_emb_out,       // [M, 2048]
    float* __restrict__ ple_xs_out,                // nullable [M, 64]
    int32_t M
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= M || h >= 16) return;

    int64_t row = __ldg(row_ids + static_cast<int64_t>(t) * 16 + h);
    if (row < 0 || row >= total_rows) row = 0;

    tf_thor_ple4::dequant_exl3_and_store(
        t, h, d, row, ngram_trellis, head_bias, ple_emb_out, ple_xs_out);
}

// Multi-lane on-stream EXL3 mul1 PLE gather from device token IDs + per-lane history table.
// Grid: dim3(M, 16, 1), Block: dim3(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_thor_ple4_exl3_gather_lanes(
    const int32_t* __restrict__ tok_ids,           // [M]
    const int32_t* __restrict__ lane_of_row,       // [M]
    const int32_t* __restrict__ row_in_lane,       // [M]
    const int32_t* __restrict__ lane_prev,         // [num_lanes * 2] = {p2, p1} per lane
    int64_t eos_id,
    const int64_t* __restrict__ layer_multipliers, // [3]
    const int64_t* __restrict__ head_vocab_sizes,  // [16]
    const int64_t* __restrict__ head_offsets,      // [16]
    int64_t total_rows,
    const uint16_t* __restrict__ ngram_trellis,    // [total_rows, 33]
    const uint16_t* __restrict__ head_bias,        // [16, 128] fp16 bits
    __nv_bfloat16* __restrict__ ple_emb_out,       // [M, 2048]
    float* __restrict__ ple_xs_out,                // nullable [M, 64]
    int32_t M
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= M || h >= 16) return;

    const int32_t lane = __ldg(lane_of_row + t);
    const int32_t rl = __ldg(row_in_lane + t);
    const int32_t h_p2 = __ldg(lane_prev + lane * 2 + 0);
    const int32_t h_p1 = __ldg(lane_prev + lane * 2 + 1);
    const int32_t cur = __ldg(tok_ids + t);
    const int32_t p1 = (rl >= 1) ? __ldg(tok_ids + t - 1) : h_p1;
    const int32_t p2 = (rl >= 2) ? __ldg(tok_ids + t - 2) : ((rl == 1) ? h_p1 : h_p2);

    const int64_t row = tf_thor_ple4::hash_row_3gram(
        cur, p1, p2, eos_id, h,
        layer_multipliers, head_vocab_sizes, head_offsets, total_rows);

    tf_thor_ple4::dequant_exl3_and_store(
        t, h, d, row, ngram_trellis, head_bias, ple_emb_out, ple_xs_out);
}
