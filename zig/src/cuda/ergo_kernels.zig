//! Embedded Amazon-FMR/Ergo (`ErgoForCausalLM`) + 2-projection TFQ5 MoE CUDA C kernel source and symbol registry.
//! TensorFold compiles `zig/kernels/cuda/ergo.cu` (`fatbin_ergo`) and `zig/kernels/cuda/tfq5.cu` (`fatbin_tfq5`)
//! at build time, while `cuda_source` provides the self-contained CUDA C source for NVRTC/PTX tooling and integrity checks.
const std = @import("std");

/// Symbols built into `kernels.ergo` (`zig/kernels/cuda/ergo.cu`).
pub const ergo_fatbin_symbols = [_][:0]const u8{
    "ergo_residual_norm_f32_bf16_k",
    "ergo_qk_norm_interleaved_rope_k",
    "ergo_qk_norm_nope_k",
    "ergo_sigmoid_topk_router_k",
    "ergo_relu2_bf16_k",
    "ergo_expert_rmsnorm_weighted_sum_bf16_k",
};

/// Symbols built into `kernels.tfq5` (`zig/kernels/cuda/tfq5_moe.cuh`).
pub const tfq5_moe_ergo_symbols = [_][:0]const u8{
    "tfq5_moe_ergo_up_relu2_bf16_k",
    "tfq5_moe_ergo_down_rmsnorm_sum_bf16_k",
};

/// All 8 Ergo serving & 2-projection TFQ5 MoE CUDA kernel entry symbols.
pub const entry_symbols = ergo_fatbin_symbols ++ tfq5_moe_ergo_symbols;

pub const SourceError = error{
    MissingEntrySymbol,
    UnbalancedBraces,
    UnbalancedParens,
    UnbalancedBrackets,
    UnterminatedComment,
    UnterminatedString,
};

/// Validates that `src` defines every required `extern "C" __global__` entry symbol and has balanced delimiters.
pub fn validateKernelSource(src: []const u8) SourceError!void {
    var braces: i64 = 0;
    var parens: i64 = 0;
    var brackets: i64 = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            i += 2;
            while (i < src.len and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            i += 2;
            var closed = false;
            while (i + 1 < src.len) : (i += 1) {
                if (src[i] == '*' and src[i + 1] == '/') {
                    i += 2;
                    closed = true;
                    break;
                }
            }
            if (!closed) return error.UnterminatedComment;
            continue;
        }
        if (c == '"' or c == '\'') {
            const quote = c;
            i += 1;
            var closed = false;
            while (i < src.len) : (i += 1) {
                if (src[i] == '\\' and i + 1 < src.len) {
                    i += 1;
                    continue;
                }
                if (src[i] == quote) {
                    i += 1;
                    closed = true;
                    break;
                }
            }
            if (!closed) return error.UnterminatedString;
            continue;
        }
        switch (c) {
            '{' => braces += 1,
            '}' => {
                braces -= 1;
                if (braces < 0) return error.UnbalancedBraces;
            },
            '(' => parens += 1,
            ')' => {
                parens -= 1;
                if (parens < 0) return error.UnbalancedParens;
            },
            '[' => brackets += 1,
            ']' => {
                brackets -= 1;
                if (brackets < 0) return error.UnbalancedBrackets;
            },
            else => {},
        }
        i += 1;
    }
    if (braces != 0) return error.UnbalancedBraces;
    if (parens != 0) return error.UnbalancedParens;
    if (brackets != 0) return error.UnbalancedBrackets;

    for (entry_symbols) |sym| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, "void {s}(", .{sym}) catch return error.MissingEntrySymbol;
        const pos = std.mem.indexOf(u8, src, needle) orelse return error.MissingEntrySymbol;
        const win_start = if (pos > 96) pos - 96 else 0;
        const prefix = src[win_start..pos];
        if (std.mem.indexOf(u8, prefix, "extern \"C\"") == null or std.mem.indexOf(u8, prefix, "__global__") == null) {
            return error.MissingEntrySymbol;
        }
    }
}

/// Complete self-contained CUDA C source for all 8 Amazon-FMR/Ergo serving & 2-projection TFQ5 MoE kernels.
pub const cuda_source: [:0]const u8 =
    \\// TensorFold Amazon-FMR/Ergo (ErgoForCausalLM) native CUDA serving kernels.
    \\// Compiled with IEEE-exact glue flags (--fmad=false --ftz=false --prec-div=true --prec-sqrt=true).
    \\#include <cuda_bf16.h>
    \\#include <math.h>
    \\#include <stdint.h>
    \\
    \\static __device__ __forceinline__ float ergo_bf16_to_f32(uint16_t b) {
    \\    return __uint_as_float(static_cast<uint32_t>(b) << 16);
    \\}
    \\
    \\static __device__ __forceinline__ uint16_t ergo_f32_to_bf16_u16(float f) {
    \\    __nv_bfloat16 b = __float2bfloat16_rn(f);
    \\    return *reinterpret_cast<const uint16_t*>(&b);
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_round_bf16_f32(float f) {
    \\    return __bfloat162float(__float2bfloat16_rn(f));
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_load_norm_w(const void* w, uint64_t idx, bool is_bf16) {
    \\    if (!w) return 1.0f;
    \\    if (is_bf16) {
    \\        return ergo_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(w) + idx));
    \\    }
    \\    return __ldg(reinterpret_cast<const float*>(w) + idx);
    \\}
    \\
    \\// Numerically stable Ergo spherical residual coefficients:
    \\//   alpha = sigmoid(s)
    \\//   beta  = sqrt(1 - alpha^2)                   for s < 1
    \\//         = alpha * sqrt(2*exp(-s) + exp(-2*s)) for s >= 1 (avoids cancellation at large s)
    \\static __device__ __forceinline__ void ergo_spherical_coeffs(float s, float& alpha, float& beta) {
    \\    float ems = expf(-s);
    \\    alpha = __fdiv_rn(1.0f, 1.0f + ems);
    \\    if (s < 1.0f) {
    \\        float rem = 1.0f - alpha * alpha;
    \\        beta = __fsqrt_rn(rem > 0.0f ? rem : 0.0f);
    \\    } else {
    \\        beta = alpha * __fsqrt_rn(2.0f * ems + ems * ems);
    \\    }
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_warp_sum(float v) {
    \\    #pragma unroll
    \\    for (int offset = 16; offset >= 1; offset >>= 1) {
    \\        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    \\    }
    \\    return v;
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_block_sum_256(float v, float* s_red, uint32_t warp, uint32_t lane) {
    \\    v = ergo_warp_sum(v);
    \\    if (lane == 0u) s_red[warp] = v;
    \\    __syncthreads();
    \\    if (warp == 0u) {
    \\        float wv = (lane < 8u) ? s_red[lane] : 0.0f;
    \\        wv = ergo_warp_sum(wv);
    \\        if (lane == 0u) s_red[0] = wv;
    \\    }
    \\    __syncthreads();
    \\    float total = s_red[0];
    \\    __syncthreads();
    \\    return total;
    \\}
    \\
    \\// ============================================================================
    \\// 1. Fused Ergo Sublayer Boundary:
    \\//    optional shared RMSNorm (bf16) -> bf16 add -> post_norm (eps=1e-12) ->
    \\//    gated spherical residual (s<1 / s>=1) -> FP32 residual + next_norm -> bf16 next_input
    \\//    grid = (num_tokens, 1, 1), block = 256.
    \\//    flags: bit 0 = post_w_bf16, bit 1 = next_w_bf16, bit 2 = shared_scale_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(256) void ergo_residual_norm_f32_bf16_k(
    \\    const uint16_t* __restrict__ branch_bf16,
    \\    const float* __restrict__ residual_in,
    \\    const void* __restrict__ post_w,
    \\    const float* __restrict__ residual_scale,
    \\    const void* __restrict__ next_w,
    \\    const uint16_t* __restrict__ shared_bf16,
    \\    const void* __restrict__ shared_scale,
    \\    float* __restrict__ residual_out,
    \\    uint16_t* __restrict__ next_input_bf16,
    \\    uint32_t hidden,
    \\    uint32_t branch_stride,
    \\    uint32_t res_stride,
    \\    uint32_t shared_stride,
    \\    uint32_t next_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    if (hidden == 0u) return;
    \\    const uint32_t tok = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\
    \\    const bool post_bf16 = (flags & 1u) != 0u;
    \\    const bool next_bf16 = (flags & 2u) != 0u;
    \\    const bool shared_w_bf16 = (flags & 4u) != 0u;
    \\    const bool has_shared = (shared_bf16 != nullptr);
    \\    const bool write_next = (next_w != nullptr && next_input_bf16 != nullptr);
    \\
    \\    const uint16_t* b_row = branch_bf16 + static_cast<uint64_t>(tok) * branch_stride;
    \\    const float* r_in_row = residual_in + static_cast<uint64_t>(tok) * res_stride;
    \\    float* r_out_row = residual_out + static_cast<uint64_t>(tok) * res_stride;
    \\    const uint16_t* sh_row = has_shared ? (shared_bf16 + static_cast<uint64_t>(tok) * shared_stride) : nullptr;
    \\    uint16_t* nxt_row = write_next ? (next_input_bf16 + static_cast<uint64_t>(tok) * next_stride) : nullptr;
    \\
    \\    __shared__ float s_red[8];
    \\    const float inv_h = __fdiv_rn(1.0f, static_cast<float>(hidden));
    \\
    \\    if (hidden <= 8192u) {
    \\        float reg[32];
    \\        uint32_t count = 0u;
    \\        float inv_rms_s = 0.0f;
    \\
    \\        if (has_shared) {
    \\            float sum_s = 0.0f;
    \\            for (uint32_t i = tid; i < hidden; i += 256u) {
    \\                float sv = ergo_bf16_to_f32(sh_row[i]);
    \\                reg[count++] = sv;
    \\                sum_s += sv * sv;
    \\            }
    \\            float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\            inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\        }
    \\
    \\        float sum_b = 0.0f;
    \\        count = 0u;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float bv = ergo_bf16_to_f32(b_row[i]);
    \\            if (has_shared) {
    \\                float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\                float s_norm = ergo_round_bf16_f32(reg[count] * inv_rms_s * sw);
    \\                bv = ergo_round_bf16_f32(bv + s_norm);
    \\            }
    \\            reg[count++] = bv;
    \\            sum_b += bv * bv;
    \\        }
    \\        float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\        float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\        float sum_r = 0.0f;
    \\        count = 0u;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\            float b_norm = reg[count] * inv_rms_b * pw;
    \\            float alpha = 0.0f, beta = 1.0f;
    \\            ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\            float res = alpha * b_norm + beta * r_in_row[i];
    \\            r_out_row[i] = res;
    \\            reg[count++] = res;
    \\            sum_r += res * res;
    \\        }
    \\
    \\        if (write_next) {
    \\            float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\            float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\            count = 0u;
    \\            for (uint32_t i = tid; i < hidden; i += 256u) {
    \\                float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\                nxt_row[i] = ergo_f32_to_bf16_u16(reg[count++] * inv_rms_r * nw);
    \\            }
    \\        }
    \\        return;
    \\    }
    \\
    \\    // General fallback for hidden > 8192 (unbounded hidden dimension).
    \\    float inv_rms_s = 0.0f;
    \\    if (has_shared) {
    \\        float sum_s = 0.0f;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float sv = ergo_bf16_to_f32(sh_row[i]);
    \\            sum_s += sv * sv;
    \\        }
    \\        float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\        inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\    }
    \\
    \\    float sum_b = 0.0f;
    \\    for (uint32_t i = tid; i < hidden; i += 256u) {
    \\        float bv = ergo_bf16_to_f32(b_row[i]);
    \\        if (has_shared) {
    \\            float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\            float s_norm = ergo_round_bf16_f32(ergo_bf16_to_f32(sh_row[i]) * inv_rms_s * sw);
    \\            bv = ergo_round_bf16_f32(bv + s_norm);
    \\        }
    \\        sum_b += bv * bv;
    \\    }
    \\    float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\    float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\    float sum_r = 0.0f;
    \\    for (uint32_t i = tid; i < hidden; i += 256u) {
    \\        float bv = ergo_bf16_to_f32(b_row[i]);
    \\        if (has_shared) {
    \\            float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\            float s_norm = ergo_round_bf16_f32(ergo_bf16_to_f32(sh_row[i]) * inv_rms_s * sw);
    \\            bv = ergo_round_bf16_f32(bv + s_norm);
    \\        }
    \\        float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\        float b_norm = bv * inv_rms_b * pw;
    \\        float alpha = 0.0f, beta = 1.0f;
    \\        ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\        float res = alpha * b_norm + beta * r_in_row[i];
    \\        r_out_row[i] = res;
    \\        sum_r += res * res;
    \\    }
    \\
    \\    if (write_next) {
    \\        float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\        float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\            nxt_row[i] = ergo_f32_to_bf16_u16(r_out_row[i] * inv_rms_r * nw);
    \\        }
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 2. Per-Head QK RMSNorm (eps=1e-12, BF16 rounded) + Interleaved-Pair (2i, 2i+1)
    \\//    FP32 RoPE (theta=1e6, double-precision phase for 1M context) for local layers.
    \\//    grid = (num_q_heads + num_kv_heads, num_tokens, 1), block = 32 (1 warp/head).
    \\//    flags: bit 0 = q_norm_bf16, bit 1 = k_norm_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(32) void ergo_qk_norm_interleaved_rope_k(
    \\    uint16_t* __restrict__ q_bf16,
    \\    uint16_t* __restrict__ k_bf16,
    \\    const void* __restrict__ q_norm_w,
    \\    const void* __restrict__ k_norm_w,
    \\    const int32_t* __restrict__ positions,
    \\    uint32_t num_q_heads,
    \\    uint32_t num_kv_heads,
    \\    uint32_t head_dim,
    \\    uint32_t q_stride,
    \\    uint32_t k_stride,
    \\    float eps,
    \\    float rope_theta,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t h_idx = blockIdx.x;
    \\    const uint32_t tok = blockIdx.y;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (h_idx >= num_q_heads + num_kv_heads || head_dim == 0u || (head_dim & 1u) != 0u) return;
    \\
    \\    const bool is_q = (h_idx < num_q_heads);
    \\    const uint32_t local_h = is_q ? h_idx : (h_idx - num_q_heads);
    \\    uint16_t* vec = is_q
    \\        ? (q_bf16 + static_cast<uint64_t>(tok) * q_stride + static_cast<uint64_t>(local_h) * head_dim)
    \\        : (k_bf16 + static_cast<uint64_t>(tok) * k_stride + static_cast<uint64_t>(local_h) * head_dim);
    \\    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    \\    const bool w_bf16 = is_q ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);
    \\
    \\    const uint32_t half_dim = head_dim >> 1;
    \\    float sum_sq = 0.0f;
    \\    for (uint32_t p = lane; p < half_dim; p += 32u) {
    \\        float v0 = ergo_bf16_to_f32(vec[2u * p]);
    \\        float v1 = ergo_bf16_to_f32(vec[2u * p + 1u]);
    \\        sum_sq += v0 * v0 + v1 * v1;
    \\    }
    \\    sum_sq = ergo_warp_sum(sum_sq);
    \\    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));
    \\
    \\    const double pos = static_cast<double>(positions[tok]);
    \\    const double log_theta = log(static_cast<double>(rope_theta));
    \\    const double inv_hd = 1.0 / static_cast<double>(head_dim);
    \\
    \\    for (uint32_t p = lane; p < half_dim; p += 32u) {
    \\        const uint32_t i0 = 2u * p;
    \\        const uint32_t i1 = i0 + 1u;
    \\        float x0 = ergo_round_bf16_f32(ergo_bf16_to_f32(vec[i0]) * inv_rms * ergo_load_norm_w(norm_w, i0, w_bf16));
    \\        float x1 = ergo_round_bf16_f32(ergo_bf16_to_f32(vec[i1]) * inv_rms * ergo_load_norm_w(norm_w, i1, w_bf16));
    \\        double inv_freq = exp(-log_theta * (static_cast<double>(i0) * inv_hd));
    \\        double angle = pos * inv_freq;
    \\        float c = static_cast<float>(cos(angle));
    \\        float s = static_cast<float>(sin(angle));
    \\        float r0 = x0 * c - x1 * s;
    \\        float r1 = x0 * s + x1 * c;
    \\        vec[i0] = ergo_f32_to_bf16_u16(r0);
    \\        vec[i1] = ergo_f32_to_bf16_u16(r1);
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 3. Per-Head QK RMSNorm (eps=1e-12, BF16 rounded) for global NoPE layers.
    \\//    grid = (num_q_heads + num_kv_heads, num_tokens, 1), block = 32 (1 warp/head).
    \\//    flags: bit 0 = q_norm_bf16, bit 1 = k_norm_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(32) void ergo_qk_norm_nope_k(
    \\    uint16_t* __restrict__ q_bf16,
    \\    uint16_t* __restrict__ k_bf16,
    \\    const void* __restrict__ q_norm_w,
    \\    const void* __restrict__ k_norm_w,
    \\    uint32_t num_q_heads,
    \\    uint32_t num_kv_heads,
    \\    uint32_t head_dim,
    \\    uint32_t q_stride,
    \\    uint32_t k_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t h_idx = blockIdx.x;
    \\    const uint32_t tok = blockIdx.y;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (h_idx >= num_q_heads + num_kv_heads || head_dim == 0u) return;
    \\
    \\    const bool is_q = (h_idx < num_q_heads);
    \\    const uint32_t local_h = is_q ? h_idx : (h_idx - num_q_heads);
    \\    uint16_t* vec = is_q
    \\        ? (q_bf16 + static_cast<uint64_t>(tok) * q_stride + static_cast<uint64_t>(local_h) * head_dim)
    \\        : (k_bf16 + static_cast<uint64_t>(tok) * k_stride + static_cast<uint64_t>(local_h) * head_dim);
    \\    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    \\    const bool w_bf16 = is_q ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);
    \\
    \\    float sum_sq = 0.0f;
    \\    for (uint32_t i = lane; i < head_dim; i += 32u) {
    \\        float v = ergo_bf16_to_f32(vec[i]);
    \\        sum_sq += v * v;
    \\    }
    \\    sum_sq = ergo_warp_sum(sum_sq);
    \\    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));
    \\
    \\    for (uint32_t i = lane; i < head_dim; i += 32u) {
    \\        float v = ergo_bf16_to_f32(vec[i]);
    \\        vec[i] = ergo_f32_to_bf16_u16(v * inv_rms * ergo_load_norm_w(norm_w, i, w_bf16));
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 4. Ergo Sigmoid + Router-Bias Top-K Router (top_k = 8, scale = 2*sqrt(2)):
    \\//    probs = sigmoid(logits), sel = probs + router_bias
    \\//    top_ids = argtopk(sel, k) (tie-break: lower expert id wins)
    \\//    top_weights[r] = (probs[top_ids[r]] / sum_j probs[top_ids[j]]) * routed_scaling_factor
    \\//    grid = (num_tokens, 1, 1), block = 32 (1 warp/token).
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(32) void ergo_sigmoid_topk_router_k(
    \\    const float* __restrict__ logits,
    \\    const float* __restrict__ router_bias,
    \\    int32_t* __restrict__ top_ids,
    \\    float* __restrict__ top_weights,
    \\    uint32_t num_tokens,
    \\    uint32_t num_experts,
    \\    uint32_t top_k,
    \\    uint32_t logit_stride,
    \\    uint32_t out_stride,
    \\    float routed_scaling_factor
    \\) {
    \\    const uint32_t tok = blockIdx.x;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (tok >= num_tokens || num_experts == 0u || top_k == 0u) return;
    \\
    \\    const uint32_t k = (top_k < num_experts) ? ((top_k <= 32u) ? top_k : 32u) : ((num_experts <= 32u) ? num_experts : 32u);
    \\    const float* l_row = logits + static_cast<uint64_t>(tok) * logit_stride;
    \\
    \\    __shared__ int32_t s_ids[32];
    \\    __shared__ float s_probs[32];
    \\
    \\    for (uint32_t r = 0u; r < k; ++r) {
    \\        float best_sc = -3.402823466e+38f;
    \\        float best_p = 0.0f;
    \\        int32_t best_id = -1;
    \\
    \\        for (uint32_t e = lane; e < num_experts; e += 32u) {
    \\            bool taken = false;
    \\            for (uint32_t prev = 0u; prev < r; ++prev) {
    \\                if (s_ids[prev] == static_cast<int32_t>(e)) {
    \\                    taken = true;
    \\                    break;
    \\                }
    \\            }
    \\            if (taken) continue;
    \\
    \\            float p = __fdiv_rn(1.0f, 1.0f + expf(-l_row[e]));
    \\            float sc = p + (router_bias ? __ldg(router_bias + e) : 0.0f);
    \\            if (best_id < 0 || sc > best_sc || (sc == best_sc && static_cast<int32_t>(e) < best_id)) {
    \\                best_sc = sc;
    \\                best_p = p;
    \\                best_id = static_cast<int32_t>(e);
    \\            }
    \\        }
    \\
    \\        #pragma unroll
    \\        for (int offset = 16; offset >= 1; offset >>= 1) {
    \\            float o_sc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, offset);
    \\            float o_p = __shfl_xor_sync(0xFFFFFFFFu, best_p, offset);
    \\            int32_t o_id = __shfl_xor_sync(0xFFFFFFFFu, best_id, offset);
    \\            if (o_id >= 0 && (best_id < 0 || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
    \\                best_sc = o_sc;
    \\                best_p = o_p;
    \\                best_id = o_id;
    \\            }
    \\        }
    \\
    \\        if (lane == 0u) {
    \\            s_ids[r] = best_id;
    \\            s_probs[r] = best_p;
    \\        }
    \\        __syncwarp();
    \\    }
    \\
    \\    float p_lane = (lane < k) ? s_probs[lane] : 0.0f;
    \\    float prob_sum = ergo_warp_sum(p_lane);
    \\    float scale = (prob_sum > 0.0f) ? __fdiv_rn(routed_scaling_factor, prob_sum) : 0.0f;
    \\
    \\    if (lane < k) {
    \\        top_ids[static_cast<uint64_t>(tok) * out_stride + lane] = s_ids[lane];
    \\        top_weights[static_cast<uint64_t>(tok) * out_stride + lane] = p_lane * scale;
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 5. Exact BF16 ReLU^2 Activation: bf16(relu(f32(x))^2)
    \\//    Used for Layer 0 dense FFN (32768) and L01..L63 shared experts (8192).
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(256) void ergo_relu2_bf16_k(
    \\    const uint16_t* __restrict__ x_in,
    \\    uint16_t* __restrict__ y_out,
    \\    uint64_t count
    \\) {
    \\    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    \\    uint64_t step = static_cast<uint64_t>(gridDim.x) * 256ull;
    \\    for (; idx < count; idx += step) {
    \\        float v = ergo_bf16_to_f32(x_in[idx]);
    \\        float r = (v > 0.0f) ? v : 0.0f;
    \\        y_out[idx] = ergo_f32_to_bf16_u16(r * r);
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 6. Standalone Ergo Per-Expert Output RMSNorm + Weighted Top-K Sum Finalize:
    \\//    For each active slot s in 0..top_k-1 with owned eid in [0, num_experts):
    \\//      y_norm_s = bf16(rms_norm_f32(ey[row, s, :], expert_norm_w[eid, :], eps))
    \\//    out[row, j] = bf16_or_f32(sum_{s} weights[row, s] * f32(y_norm_s[j]))
    \\//    grid = (rows, 1, 1), block = 256 (8 warps compute top_k=8 norms in parallel).
    \\//    flags: bit 0 = in_f32, bit 1 = out_f32, bit 2 = norm_w_bf16.
    \\// ============================================================================
    \\extern "C" __global__ __launch_bounds__(256) void ergo_expert_rmsnorm_weighted_sum_bf16_k(
    \\    const void* __restrict__ ey,
    \\    const void* __restrict__ expert_norm_w,
    \\    const int32_t* __restrict__ picks,
    \\    const float* __restrict__ weights,
    \\    void* __restrict__ out,
    \\    uint32_t dims,
    \\    uint32_t num_experts,
    \\    uint32_t top_k,
    \\    uint32_t pick_stride,
    \\    uint32_t weight_stride,
    \\    uint32_t slot_stride,
    \\    uint32_t out_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    if (dims == 0u || top_k == 0u) return;
    \\    const uint32_t row = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\
    \\    const bool in_f32 = (flags & 1u) != 0u;
    \\    const bool out_f32 = (flags & 2u) != 0u;
    \\    const bool norm_bf16 = (flags & 4u) != 0u;
    \\    const uint32_t k = (top_k <= 32u) ? top_k : 32u;
    \\
    \\    __shared__ int32_t s_eid[32];
    \\    __shared__ float s_w[32];
    \\    __shared__ float s_inv_rms[32];
    \\
    \\    const float inv_d = __fdiv_rn(1.0f, static_cast<float>(dims));
    \\
    \\    // Phase 1: each warp reduces sum-of-squares for one expert slot in parallel.
    \\    for (uint32_t s = warp; s < k; s += 8u) {
    \\        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\        if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
    \\            if (lane == 0u) {
    \\                s_eid[s] = -1;
    \\                s_w[s] = 0.0f;
    \\                s_inv_rms[s] = 0.0f;
    \\            }
    \\            continue;
    \\        }
    \\        const uint64_t base = (static_cast<uint64_t>(row) * slot_stride + s) * dims;
    \\        float sum_sq = 0.0f;
    \\        if (in_f32) {
    \\            const float* src = reinterpret_cast<const float*>(ey) + base;
    \\            for (uint32_t j = lane; j < dims; j += 32u) {
    \\                float v = src[j];
    \\                sum_sq += v * v;
    \\            }
    \\        } else {
    \\            const uint16_t* src = reinterpret_cast<const uint16_t*>(ey) + base;
    \\            for (uint32_t j = lane; j < dims; j += 32u) {
    \\                float v = ergo_bf16_to_f32(src[j]);
    \\                sum_sq += v * v;
    \\            }
    \\        }
    \\        sum_sq = ergo_warp_sum(sum_sq);
    \\        if (lane == 0u) {
    \\            s_eid[s] = eid;
    \\            s_w[s] = weights[static_cast<uint64_t>(row) * weight_stride + s];
    \\            s_inv_rms[s] = __fdiv_rn(1.0f, __fsqrt_rn(sum_sq * inv_d + eps));
    \\        }
    \\    }
    \\    __syncthreads();
    \\
    \\    // Phase 2: coalesced per-channel BF16-rounded RMSNorm + FP32 weighted sum across top_k.
    \\    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    \\    for (uint32_t j = tid; j < dims; j += 256u) {
    \\        float acc = 0.0f;
    \\        for (uint32_t s = 0u; s < k; ++s) {
    \\            int32_t eid = s_eid[s];
    \\            if (eid < 0) continue;
    \\            const uint64_t base = (static_cast<uint64_t>(row) * slot_stride + s) * dims + j;
    \\            float y = in_f32
    \\                ? reinterpret_cast<const float*>(ey)[base]
    \\                : ergo_bf16_to_f32(reinterpret_cast<const uint16_t*>(ey)[base]);
    \\            float nw = ergo_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + j, norm_bf16);
    \\            float y_norm = ergo_round_bf16_f32(y * s_inv_rms[s] * nw);
    \\            acc += s_w[s] * y_norm;
    \\        }
    \\        if (out_f32) {
    \\            reinterpret_cast<float*>(out)[out_base + j] = acc;
    \\        } else {
    \\            reinterpret_cast<uint16_t*>(out)[out_base + j] = ergo_f32_to_bf16_u16(acc);
    \\        }
    \\    }
    \\}
    \\
    \\// ============================================================================
    \\// 7 & 8. Self-Contained TFQ5 Weyl 16-bit Trellis + 2-Projection Ergo MoE Kernels
    \\//        (bit-identical to zig/kernels/cuda/tfq5_common.cuh + tfq5_moe.cuh)
    \\// ============================================================================
    \\#include <cuda_fp16.h>
    \\
    \\struct Tfq5ExpertMeta {
    \\    uint64_t gate_word_off, up_word_off, down_word_off;
    \\    uint32_t gate_sc_off, up_sc_off, down_sc_off;
    \\    uint32_t gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
    \\    uint32_t gate_rate_x2, up_rate_x2, down_rate_x2, flags;
    \\    uint32_t pad0;
    \\};
    \\
    \\static __device__ __forceinline__ void ergo_tfq5_fwht128_simd4(float4& v, uint32_t lane) {
    \\    #pragma unroll
    \\    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
    \\        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
    \\        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
    \\        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
    \\        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
    \\        bool lo = (lane & d) == 0u;
    \\        v.x = lo ? (v.x + ox) : (ox - v.x);
    \\        v.y = lo ? (v.y + oy) : (oy - v.y);
    \\        v.z = lo ? (v.z + oz) : (oz - v.z);
    \\        v.w = lo ? (v.w + ow) : (ow - v.w);
    \\    }
    \\    float a0 = v.x + v.y, b0 = v.x - v.y;
    \\    float a1 = v.z + v.w, b1 = v.z - v.w;
    \\    constexpr float inv = 0.08838834764831845f;
    \\    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
    \\}
    \\
    \\static __device__ __forceinline__ float4 ergo_tfq5_load4_x(const void* x, uint64_t off, uint32_t in_f32) {
    \\    if (in_f32) {
    \\        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + off);
    \\    }
    \\    uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + off);
    \\    __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    \\    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    \\    float2 fa = __bfloat1622float2(a);
    \\    float2 fb = __bfloat1622float2(b);
    \\    return make_float4(fa.x, fa.y, fb.x, fb.y);
    \\}
    \\
    \\static __device__ __forceinline__ float4 ergo_tfq5_mul_half4(float4 v, const uint16_t* vec, uint32_t off) {
    \\    if (!vec) return v;
    \\    uint2 raw = *reinterpret_cast<const uint2*>(vec + off);
    \\    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    \\    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    \\    return make_float4(v.x * fa.x, v.y * fa.y, v.z * fb.x, v.w * fb.y);
    \\}
    \\
    \\static __device__ __forceinline__ float4 ergo_tfq5_mul_su(
    \\    float4 v, const uint16_t* su_sv, uint32_t base_off, uint32_t col, bool enabled
    \\) {
    \\    if (!enabled || !su_sv) return v;
    \\    return ergo_tfq5_mul_half4(v, su_sv + base_off, col);
    \\}
    \\
    \\static __device__ __forceinline__ void ergo_tfq5_store4_y(void* out, uint64_t off, float4 v, uint32_t out_f32) {
    \\    if (out_f32) {
    \\        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + off) = v;
    \\        return;
    \\    }
    \\    __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
    \\    __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
    \\    uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    \\    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + off) = raw;
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ uint32_t ergo_tfq5_vw(const uint32_t* __restrict__ tw, uint32_t idx) {
    \\    constexpr uint32_t nwords = 4u * RATE_X2;
    \\    if (idx == 0u) return 0x5A5Au;
    \\    return (idx <= nwords) ? __ldg(tw + (idx - 1u)) : 0u;
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ uint64_t ergo_tfq5_lane_bits(const uint32_t* __restrict__ tw, uint32_t lane) {
    \\    constexpr uint32_t k_even = RATE_X2 >> 1;
    \\    uint32_t b0 = 16u + 4u * lane * RATE_X2 + k_even;
    \\    uint32_t widx = b0 >> 5;
    \\    uint32_t off = b0 & 31u;
    \\    uint64_t t0 = static_cast<uint64_t>(ergo_tfq5_vw<RATE_X2>(tw, widx));
    \\    uint64_t t1 = static_cast<uint64_t>(ergo_tfq5_vw<RATE_X2>(tw, widx + 1u));
    \\    uint64_t hi = (t0 << 32) | t1;
    \\    if (!off) return hi;
    \\    uint64_t t2 = static_cast<uint64_t>(ergo_tfq5_vw<RATE_X2>(tw, widx + 2u));
    \\    return (hi << off) | (t2 >> (32u - off));
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ void ergo_tfq5_decode_f16(
    \\    const uint32_t* __restrict__ tw, uint32_t lane, const uint16_t* __restrict__ s_lut, uint16_t (&w)[8]
    \\) {
    \\    constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
    \\    uint64_t bits = ergo_tfq5_lane_bits<RATE_X2>(tw, lane);
    \\    #pragma unroll
    \\    for (uint32_t pair = 0u; pair < 4u; ++pair) {
    \\        uint32_t s_e = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2)) & 0xFFFFu);
    \\        uint32_t s_o = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFu);
    \\        w[2u * pair] = s_lut[(s_e * 0x61C88647u) >> 21];
    \\        w[2u * pair + 1u] = s_lut[(s_o * 0x61C88647u) >> 21];
    \\    }
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ void ergo_tfq5_block_accum(
    \\    const uint32_t* __restrict__ blk_w, float fsc, const uint16_t* __restrict__ s_lut,
    \\    const float* __restrict__ s_xrot, uint32_t warp, uint32_t lane,
    \\    float& acc_lo, float& acc_hi
    \\) {
    \\    constexpr uint32_t tw = 4u * RATE_X2;
    \\    uint32_t t = lane & 3u;
    \\    float blo = 0.0f, bhi = 0.0f;
    \\    #pragma unroll
    \\    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
    \\        uint16_t w[8];
    \\        ergo_tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, s_lut, w);
    \\        float2 x01 = *reinterpret_cast<const float2*>(s_xrot + tc8 * 16u + 2u * t);
    \\        float2 x89 = *reinterpret_cast<const float2*>(s_xrot + tc8 * 16u + 2u * t + 8u);
    \\        float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w[0]));
    \\        float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w[2]));
    \\        float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&w[4]));
    \\        float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&w[6]));
    \\        blo = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x89.x, fmaf(w23.y, x89.y, blo))));
    \\        bhi = fmaf(w45.x, x01.x, fmaf(w45.y, x01.y, fmaf(w67.x, x89.x, fmaf(w67.y, x89.y, bhi))));
    \\    }
    \\    acc_lo = fmaf(blo, fsc, acc_lo);
    \\    acc_hi = fmaf(bhi, fsc, acc_hi);
    \\}
    \\
    \\static __device__ __forceinline__ void ergo_tfq5_block_dispatch(
    \\    uint32_t rate_x2, const uint32_t* __restrict__ row_w, uint32_t bc, float fsc,
    \\    const uint16_t* __restrict__ s_lut, const float* __restrict__ s_xrot,
    \\    uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi
    \\) {
    \\    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (256ull * rate_x2);
    \\    switch (rate_x2) {
    \\        case 3u:  ergo_tfq5_block_accum<3>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 4u:  ergo_tfq5_block_accum<4>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 5u:  ergo_tfq5_block_accum<5>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 6u:  ergo_tfq5_block_accum<6>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 7u:  ergo_tfq5_block_accum<7>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 8u:  ergo_tfq5_block_accum<8>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 9u:  ergo_tfq5_block_accum<9>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 10u: ergo_tfq5_block_accum<10>(blk_w, fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        default: break;
    \\    }
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_tfq5_relu2_bf16_f32(float v) {
    \\    float r = (v > 0.0f) ? v : 0.0f;
    \\    return __bfloat162float(__float2bfloat16_rn(r * r));
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void tfq5_moe_ergo_up_relu2_bf16_k(
    \\    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    \\    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    \\    const uint16_t* __restrict__ lut_f16, const void* __restrict__ x,
    \\    const int32_t* __restrict__ picks, void* __restrict__ act_out,
    \\    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    \\    uint32_t pick_stride, uint32_t x_stride, uint32_t flags
    \\) {
    \\    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    \\    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    \\    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    \\
    \\    __shared__ alignas(16) uint16_t s_lut[2048];
    \\    __shared__ alignas(16) float s_xu[128];
    \\    __shared__ alignas(16) float s_yu[128];
    \\
    \\    uint32_t tid = threadIdx.x;
    \\    uint32_t warp = tid >> 5, lane = tid & 31u;
    \\    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    \\    __syncthreads();
    \\
    \\    Tfq5ExpertMeta em = metas[eid];
    \\    uint32_t nbc = dims >> 7;
    \\    uint32_t in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    \\    bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    \\
    \\    const uint32_t* u_row_w = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    \\    const uint16_t* u_row_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    \\
    \\    float ulo = 0.0f, uhi = 0.0f;
    \\    for (uint32_t bc = 0u; bc < nbc; ++bc) {
    \\        if (warp == 0u) {
    \\            uint32_t col = bc * 128u + lane * 4u;
    \\            float4 vx = ergo_tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
    \\            vx = ergo_tfq5_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
    \\            ergo_tfq5_fwht128_simd4(vx, lane);
    \\            *reinterpret_cast<float4*>(s_xu + lane * 4u) = vx;
    \\        }
    \\        __syncthreads();
    \\        float usc = __half2float(*reinterpret_cast<const __half*>(&u_row_sc[bc]));
    \\        ergo_tfq5_block_dispatch(em.up_rate_x2, u_row_w, bc, usc, s_lut, s_xu, warp, lane, ulo, uhi);
    \\        __syncthreads();
    \\    }
    \\
    \\    ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 1); ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 2);
    \\    uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 1); uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 2);
    \\
    \\    uint32_t g = lane >> 2, t = lane & 3u;
    \\    if (t == 0u) {
    \\        s_yu[warp * 16u + g] = ulo;
    \\        s_yu[warp * 16u + g + 8u] = uhi;
    \\    }
    \\    __syncthreads();
    \\    if (warp == 0u) {
    \\        float4 vu = *reinterpret_cast<const float4*>(s_yu + lane * 4u);
    \\        ergo_tfq5_fwht128_simd4(vu, lane);
    \\        uint32_t col = br * 128u + lane * 4u;
    \\        vu = ergo_tfq5_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
    \\        float4 va = make_float4(
    \\            ergo_tfq5_relu2_bf16_f32(vu.x),
    \\            ergo_tfq5_relu2_bf16_f32(vu.y),
    \\            ergo_tfq5_relu2_bf16_f32(vu.z),
    \\            ergo_tfq5_relu2_bf16_f32(vu.w)
    \\        );
    \\        ergo_tfq5_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter + col, va, act_f32);
    \\    }
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void tfq5_moe_ergo_down_rmsnorm_sum_bf16_k(
    \\    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    \\    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    \\    const uint16_t* __restrict__ lut_f16, const void* __restrict__ act_in,
    \\    const void* __restrict__ expert_norm_w, const int32_t* __restrict__ picks,
    \\    const float* __restrict__ weights, void* __restrict__ out,
    \\    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    \\    uint32_t pick_stride, uint32_t weight_stride, uint32_t out_stride,
    \\    float eps, uint32_t flags
    \\) {
    \\    if (dims == 0u || (dims & 127u) != 0u || dims > 8192u || inter == 0u || (inter & 127u) != 0u) return;
    \\    const uint32_t row = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5, lane = tid & 31u;
    \\    const uint32_t g = lane >> 2, t = lane & 3u;
    \\    const uint32_t half = tid >> 7;
    \\    const uint32_t local_col = tid & 127u;
    \\
    \\    const uint32_t nbr = dims >> 7;
    \\    const uint32_t nbc = inter >> 7;
    \\    const uint32_t n_owned = (half == 0u) ? ((nbr + 1u) >> 1) : (nbr >> 1);
    \\    const bool out_f32 = ((flags >> 1) & 1u) != 0u;
    \\    const uint32_t act_f32 = (flags >> 2) & 1u;
    \\    const bool norm_bf16 = ((flags >> 3) & 1u) != 0u;
    \\
    \\    __shared__ alignas(16) uint16_t s_lut[2048];
    \\    __shared__ alignas(16) float s_xrot[128];
    \\    __shared__ alignas(16) float s_yrot[128];
    \\    __shared__ float s_red[8];
    \\
    \\    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    \\    __syncthreads();
    \\
    \\    float reg_acc[32];
    \\    for (uint32_t k = 0u; k < n_owned; ++k) reg_acc[k] = 0.0f;
    \\
    \\    for (uint32_t s = 0u; s < top_k; ++s) {
    \\        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\        if (eid < 0 || static_cast<uint32_t>(eid) >= experts) continue;
    \\
    \\        const Tfq5ExpertMeta em = metas[eid];
    \\        const float w_s = weights[static_cast<uint64_t>(row) * weight_stride + s];
    \\        const uint64_t slot_flat = static_cast<uint64_t>(row) * top_k + s;
    \\        const bool d_has_su = (em.flags & 16u) != 0u;
    \\        const bool d_has_sv = (em.flags & 32u) != 0u;
    \\
    \\        float reg_y[32];
    \\        float sum_sq = 0.0f;
    \\
    \\        for (uint32_t br = 0u; br < nbr; ++br) {
    \\            const uint32_t* d_row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    \\            const uint16_t* d_row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    \\            float acc_lo = 0.0f, acc_hi = 0.0f;
    \\
    \\            for (uint32_t bc = 0u; bc < nbc; ++bc) {
    \\                if (warp == 0u) {
    \\                    uint32_t col = bc * 128u + lane * 4u;
    \\                    float4 vx = ergo_tfq5_load4_x(act_in, slot_flat * inter + col, act_f32);
    \\                    vx = ergo_tfq5_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
    \\                    ergo_tfq5_fwht128_simd4(vx, lane);
    \\                    *reinterpret_cast<float4*>(s_xrot + lane * 4u) = vx;
    \\                }
    \\                __syncthreads();
    \\                float dsc = __half2float(*reinterpret_cast<const __half*>(&d_row_sc[bc]));
    \\                ergo_tfq5_block_dispatch(em.down_rate_x2, d_row_w, bc, dsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi);
    \\                __syncthreads();
    \\            }
    \\
    \\            acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1); acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    \\            acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1); acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    \\            if (t == 0u) {
    \\                s_yrot[warp * 16u + g] = acc_lo;
    \\                s_yrot[warp * 16u + g + 8u] = acc_hi;
    \\            }
    \\            __syncthreads();
    \\
    \\            if (warp == 0u) {
    \\                float4 vy = *reinterpret_cast<const float4*>(s_yrot + lane * 4u);
    \\                ergo_tfq5_fwht128_simd4(vy, lane);
    \\                uint32_t col = br * 128u + lane * 4u;
    \\                vy = ergo_tfq5_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
    \\                *reinterpret_cast<float4*>(s_yrot + lane * 4u) = vy;
    \\            }
    \\            __syncthreads();
    \\
    \\            if ((br & 1u) == half) {
    \\                float val = s_yrot[local_col];
    \\                reg_y[br >> 1] = val;
    \\                sum_sq += val * val;
    \\            }
    \\            __syncthreads();
    \\        }
    \\
    \\        float tot_sq = ergo_block_sum_256(sum_sq, s_red, warp, lane);
    \\        float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(tot_sq, static_cast<float>(dims)) + eps));
    \\
    \\        for (uint32_t k = 0u; k < n_owned; ++k) {
    \\            uint32_t col = ((k << 1) | half) * 128u + local_col;
    \\            float nw = ergo_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + col, norm_bf16);
    \\            float y_norm = ergo_round_bf16_f32(reg_y[k] * inv_rms * nw);
    \\            reg_acc[k] = fmaf(w_s, y_norm, reg_acc[k]);
    \\        }
    \\    }
    \\
    \\    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    \\    for (uint32_t k = 0u; k < n_owned; ++k) {
    \\        uint32_t col = ((k << 1) | half) * 128u + local_col;
    \\        if (out_f32) {
    \\            reinterpret_cast<float*>(out)[out_base + col] = reg_acc[k];
    \\        } else {
    \\            reinterpret_cast<uint16_t*>(out)[out_base + col] = ergo_f32_to_bf16_u16(reg_acc[k]);
    \\        }
    \\    }
    \\}
;

test "CUDA Ergo: embedded CUDA C kernel source defines all 8 symbols with balanced syntax" {
    try validateKernelSource(cuda_source);
    try std.testing.expectEqual(@as(usize, 8), entry_symbols.len);
    try std.testing.expectError(error.UnbalancedBraces, validateKernelSource("extern \"C\" __global__ void foo() {{"));
    try std.testing.expectError(error.MissingEntrySymbol, validateKernelSource("extern \"C\" __global__ void other_k() {}"));
}
