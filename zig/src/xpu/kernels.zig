//! Our .cl kernels compiled to SPIR-V by ocloc at build time, embedded in the binary.

const options = @import("kernel_options");

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

/// False in host-only builds (no -Dxpu); every image is then empty.
pub const available = options.with_kernels;
/// The device has DPAS (-Dxpu-dpas); without it DPAS kernels build from fallbacks and models route around them.
pub const dpas = options.dpas;

pub const basic: []const u8 = if (available) &Blob("spv_basic").bytes else &.{};
pub const qmv4: []const u8 = if (available) &Blob("spv_qmv4").bytes else &.{};
pub const moe: []const u8 = if (available) &Blob("spv_moe").bytes else &.{};
pub const mamba: []const u8 = if (available) &Blob("spv_mamba").bytes else &.{};
pub const attn: []const u8 = if (available) &Blob("spv_attn").bytes else &.{};
pub const glue: []const u8 = if (available) &Blob("spv_glue").bytes else &.{};
pub const vadd: []const u8 = if (available) &Blob("spv_vadd").bytes else &.{};
pub const nem_rows: []const u8 = if (available) &Blob("spv_nem_rows").bytes else &.{};
/// nem_rows built for windows of at most 1, 2, 4 and 8 rows (fewer registers a lane).
pub const nem_rows_r: [4][]const u8 = if (available) .{ &Blob("spv_nem_rows_r1").bytes, &Blob("spv_nem_rows_r2").bytes, &Blob("spv_nem_rows_r4").bytes, &Blob("spv_nem_rows_r8").bytes } else .{ &.{}, &.{}, &.{}, &.{} };
pub const nem_prow: []const u8 = if (available) &Blob("spv_nem_prow").bytes else &.{};
/// nem_prow with 4 outputs a sub-group (8 x 4 tiles): fastest of PR, PO in {2, 4, 8} on Gen12LP, where 8 x 8 spills.
pub const nem_prow_gen12: []const u8 = if (available) &Blob("spv_nem_prow_gen12").bytes else &.{};
pub const nem_attn_dec: []const u8 = if (available) &Blob("spv_nem_attn_dec").bytes else &.{};
pub const lfm3: []const u8 = if (available) &Blob("spv_lfm3").bytes else &.{};
pub const lfm3_mv: []const u8 = if (available) &Blob("spv_lfm3_mv").bytes else &.{};
/// lfm3.cl at 2 query heads a KV head (Qwen3-0.6B, 16 on 8): its norms, SwiGLU and attention for Qwen3-ASR.
pub const lfm3_gq2: []const u8 = if (available) &Blob("spv_lfm3_gq2").bytes else &.{};
/// lfm3.cl at 6 query heads a KV head (Nanbeige4.3-3B, 48 on 8): its attention partials and SwiGLU.
pub const lfm3_gq6: []const u8 = if (available) &Blob("spv_lfm3_gq6").bytes else &.{};
/// Nanbeige4.3-3B's own ops: packed int4/int8 projections and the bf16 head, norms, RoPE, the ungated merge.
pub const nanbeige43: []const u8 = if (available) &Blob("spv_nanbeige43").bytes else &.{};
/// Qwen3-ASR's own ops: bf16 Linear and conv, LayerNorm, GELU, the tower's attention, Qwen3 QK norm and RoPE.
pub const qwen3_asr: []const u8 = if (available) &Blob("spv_qwen3_asr").bytes else &.{};
/// Qwen3-ASR's one-row Linear, asr_gemm's bits at one row, in its own image.
pub const qwen3_asr_mv: []const u8 = if (available) &Blob("spv_qwen3_asr_mv").bytes else &.{};
/// Arc Pro B70 / Xe2 lossless F16/BF16 split-KV FlashAttention decode (partial and merge).
pub const b70_flash_attn_decode: []const u8 = if (available) &Blob("spv_b70_flash_attn_decode").bytes else &.{};
