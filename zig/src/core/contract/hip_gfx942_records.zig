//! Compiler-bound CDNA3 measurements, separate from the four frozen RDNA resource tables.
const std = @import("std");
const limits = @import("limits.zig");
pub const compiler = @embedFile("measurements/gfx942-compiler.txt");
pub const measured = @embedFile("measurements/gfx942-clang24.tsv");
pub const compiler_sha256 = "c8afd5470294b9ad1146739d9f9773e390a56dc32a0ef86cf7b5cc689b9f612f";
pub const source_sha256 = "3ef9062c7f5b5543c668f0e51f2f5fd5abbbf83f20c98fa066e892fa50199269";
pub const Row = struct { symbol: []const u8, usage: limits.HipUsage, agprs: u32 };
pub const rows = parse();

fn parse() [955]Row {
    @setEvalBranchQuota(2_000_000);
    var result: [955]Row = undefined;
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, measured, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#' or std.mem.startsWith(u8, line, "symbol\t")) continue;
        if (count == result.len) @compileError("too many gfx942 measurement rows");
        var fields = std.mem.splitScalar(u8, line, '\t');
        const symbol = fields.next() orelse @compileError("missing gfx942 symbol");
        var values: [7]u32 = undefined;
        for (&values) |*v| v.* = std.fmt.parseUnsigned(u32, fields.next() orelse @compileError("missing gfx942 field"), 10) catch @compileError("invalid gfx942 field");
        if (fields.next() != null) @compileError("extra gfx942 field");
        result[count] = .{ .symbol = symbol, .usage = .{ .vgprs = values[0], .sgprs = values[1], .lds = values[3], .private = values[4], .wave = values[5], .bound = values[6] }, .agprs = values[2] };
        count += 1;
    }
    if (count != result.len) @compileError("incomplete gfx942 measurement table");
    return result;
}

// Group 28 postdates the pinned TSV. TheRock 10.1 and 7.13 both emit these wave64 trap bodies on gfx942.
const affine_traps = [_]Row{
    affineTrap("_ZN2tf4rocm16affine_wmma_pairILi4EEEvNS0_6AffineE", 256),
    affineTrap("_ZN2tf4rocm16affine_wmma_pairILi8EEEvNS0_6AffineE", 256),
    affineTrap("_ZN2tf4rocm16affine_wmma_slimILi8EEEvNS0_6AffineE", 512),
};

// SiOQ v0.9.8 HIP kernels trap on gfx942 (wave32 RDNA-only group).
const sioq_traps = [_]Row{
    affineTrap("tf_hip_sioq_concat_cols_bf16", 256),
    affineTrap("tf_hip_sioq_f32_to_bf16", 256),
    affineTrap("tf_hip_sioq_fwht128_quant_i8_blk128", 128),
    affineTrap("tf_hip_sioq_fwht128_quant_i8_row", 128),
    affineTrap("tf_hip_sioq_hi6_lut64_decode_m1", 64),
    affineTrap("tf_hip_sioq_hi6_lut64_decode_m4", 256),
    affineTrap("tf_hip_sioq_hi6_lut64_decode_m8", 256),
    affineTrap("tf_hip_sioq_hi6_lut64_prefill", 256),
    affineTrap("tf_hip_sioq_hi6_unif_decode_m1", 128),
    affineTrap("tf_hip_sioq_hi6_unif_decode_m4", 128),
    affineTrap("tf_hip_sioq_hi6_unif_decode_m8", 128),
    affineTrap("tf_hip_sioq_hi6_unif_prefill", 256),
    affineTrap("tf_hip_sioq_hsq4_g16_decode_blk128_m1", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_decode_blk128_m4", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_decode_blk128_m8", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_decode_m1", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_decode_m4", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_decode_m8", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_moe_down", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_moe_down_wmma", 256),
    affineTrap("tf_hip_sioq_hsq4_g16_moe_gu_silu", 128),
    affineTrap("tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma", 256),
    affineTrap("tf_hip_sioq_hsq4_g16_prefill", 256),
    affineTrap("tf_hip_sioq_hsq4_g16_prefill_blk128", 256),
};

// NVFP4 W4A16 WMMA (group 7) postdates the pinned TSV; same compiler: traps plus repack.
const nv4_rows = [_]Row{
    affineTrap("tf_nv4_r16", 128),
    affineTrap("tf_nv4_r32", 256),
    affineTrap("tf_nv4_r32_w4", 128),
    affineTrap("tf_nv4_r32_pair", 256),
    affineTrap("tf_nv4_r48", 256),
    affineTrap("tf_nv4_r64", 256),
    affineTrap("tf_nv4_d128", 256),
    affineTrap("tf_nv4_d128_pair", 256),
    .{ .symbol = "tf_nv4_pack", .usage = .{ .vgprs = 19, .sgprs = 26, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_embed_nvfp4", .usage = .{ .vgprs = 13, .sgprs = 25, .wave = 64, .bound = 1024 }, .agprs = 0 },
};

// Muse Glimmer NVFP4 prompt GEMMs trap off gfx12, with wave64 trap resources.
const mg_prefill_traps = [_]Row{
    affineTrap("tf_mg_pre_gemm_bf16", 256),
    affineTrap("tf_mg_pre_swiglu_bf16", 256),
    affineTrap("tf_mg_pre_gemm_bf16_tall", 512),
    affineTrap("tf_mg_pre_swiglu_bf16_tall", 512),
};

// DFlash2 fused/batched draft and gfx12 WMMA draft kernels trap on gfx942 (RDNA-only wave32/WMMA12).
const draft_ext_traps = [_]Row{
    affineTrap("tf_draft_gather_batch", 256),
    affineTrap("tf_draft_ring_put_batch", 256),
    affineTrap("tf_draft_rms", 256),
    affineTrap("tf_draft_dyn_conv_rms", 256),
    affineTrap("tf_draft_dyn_conv_mask_rms", 256),
    affineTrap("tf_draft_qk_rope", 256),
    affineTrap("tf_draft_chain_probs", 640),
    affineTrap("tf_draft_bf16_gemm_16x64", 128),
    affineTrap("tf_draft_bf16_gemm_32x32_k128", 128),
    affineTrap("tf_draft_bf16_gemm_32x32_k256", 128),
    affineTrap("tf_draft_bf16_gemm_64x64", 128),
    affineTrap("tf_draft_bf16_gemm_64x64_k128", 256),
    affineTrap("tf_draft_bf16_gemm_128x64", 256),
    affineTrap("tf_draft_bf16_gemm_128x64_k128", 256),
    affineTrap("tf_draft_bf16_gemm_128x128", 256),
    affineTrap("tf_draft_bf16_gemm_16x16_wk8", 256),
    affineTrap("tf_draft_bf16_gemm_32x16_wk8", 256),
};

// Opt-in gfx12 DFlash2 4-bit MLX WMMA tiles trap on gfx942 (RDNA4-only WMMA12).
const draft_wmma12_traps = [_]Row{
    affineTrap("tf_affine_wmma12_m1_n1_g32", 256),
    affineTrap("tf_affine_wmma12_m1_n1_g64", 256),
    affineTrap("tf_affine_wmma12_m1_n1_g128", 256),
    affineTrap("tf_affine_wmma12_m1_n2_g32", 256),
    affineTrap("tf_affine_wmma12_m1_n2_g64", 256),
    affineTrap("tf_affine_wmma12_m1_n2_g128", 256),
    affineTrap("tf_affine_wmma12_m1_n4_g32", 256),
    affineTrap("tf_affine_wmma12_m1_n4_g64", 256),
    affineTrap("tf_affine_wmma12_m1_n4_g128", 256),
    affineTrap("tf_affine_wmma12_m2_n1_g32", 256),
    affineTrap("tf_affine_wmma12_m2_n1_g64", 256),
    affineTrap("tf_affine_wmma12_m2_n1_g128", 256),
    affineTrap("tf_affine_wmma12_m2_n2_g32", 256),
    affineTrap("tf_affine_wmma12_m2_n2_g64", 256),
    affineTrap("tf_affine_wmma12_m2_n2_g128", 256),
    affineTrap("tf_affine_wmma12_m2_n4_g32", 256),
    affineTrap("tf_affine_wmma12_m2_n4_g64", 256),
    affineTrap("tf_affine_wmma12_m2_n4_g128", 256),
    affineTrap("tf_affine_wmma12_m3_n1_g32", 256),
    affineTrap("tf_affine_wmma12_m3_n1_g64", 256),
    affineTrap("tf_affine_wmma12_m3_n1_g128", 256),
    affineTrap("tf_affine_wmma12_m4_n1_g32", 256),
    affineTrap("tf_affine_wmma12_m4_n1_g64", 256),
    affineTrap("tf_affine_wmma12_m4_n1_g128", 256),
    affineTrap("tf_affine_wmma12_m1_pair_g32", 256),
    affineTrap("tf_affine_wmma12_m1_pair_g64", 256),
    affineTrap("tf_affine_wmma12_m1_pair_g128", 256),
    affineTrap("tf_affine_wmma12_m2_pair_g32", 256),
    affineTrap("tf_affine_wmma12_m2_pair_g64", 256),
    affineTrap("tf_affine_wmma12_m2_pair_g128", 256),
    affineTrap("tf_affine_wmma12_m1_dynconv_g32", 256),
    affineTrap("tf_affine_wmma12_m1_dynconv_g64", 256),
    affineTrap("tf_affine_wmma12_m1_dynconv_g128", 256),
    affineTrap("tf_affine_wmma12_m1_rms_dynconv_g32", 256),
    affineTrap("tf_affine_wmma12_m1_rms_dynconv_g64", 256),
    affineTrap("tf_affine_wmma12_m1_rms_dynconv_g128", 256),
    affineTrap("tf_affine_wmma12_m1_n1_rms_dynconv_g32", 256),
    affineTrap("tf_affine_wmma12_m1_n1_rms_dynconv_g64", 256),
    affineTrap("tf_affine_wmma12_m1_n1_rms_dynconv_g128", 256),
};

// Muse Glimmer lossless text and verbatim BF16 attention kernels on gfx942 (traps for gfx12-only, measured for shared).
const mg_text_rows = [_]Row{
    .{ .symbol = "tf_mg_embed_norm", .usage = .{ .vgprs = 32, .sgprs = 30, .lds = 32, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_rms", .usage = .{ .vgprs = 12, .sgprs = 26, .lds = 32, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_post_add_rms", .usage = .{ .vgprs = 128, .sgprs = 38, .lds = 64, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_qk", .usage = .{ .vgprs = 24, .sgprs = 23, .lds = 528, .private = 0, .wave = 64, .bound = 128 }, .agprs = 0 },
    .{ .symbol = "tf_mg_softcap", .usage = .{ .vgprs = 8, .sgprs = 14, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_argmax_f32", .usage = .{ .vgprs = 12, .sgprs = 30, .lds = 64, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_qk_kv", .usage = .{ .vgprs = 36, .sgprs = 34, .lds = 0, .private = 0, .wave = 64, .bound = 128 }, .agprs = 0 },
    .{ .symbol = "tf_mg_snap_copy", .usage = .{ .vgprs = 10, .sgprs = 19, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_e4m3_to_bf16", .usage = .{ .vgprs = 9, .sgprs = 12, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mg_attn_merge", .usage = .{ .vgprs = 17, .sgprs = 29, .lds = 0, .private = 0, .wave = 64, .bound = 512 }, .agprs = 0 },
    .{ .symbol = "tf_mg_attn_merge128", .usage = .{ .vgprs = 25, .sgprs = 32, .lds = 0, .private = 0, .wave = 64, .bound = 32 }, .agprs = 0 },
    .{ .symbol = "tf_mg_kv_write_bf16", .usage = .{ .vgprs = 16, .sgprs = 26, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    affineTrap("tf_mg_qk_kv_row", 256),
    affineTrap("tf_mg_nv4_tail_r16", 128),
    affineTrap("tf_mg_nv4_tail_r32", 256),
    affineTrap("tf_mg_attn_prefill_bf16", 512),
    affineTrap("tf_mg_attn_decode_bf16", 128),
    affineTrap("tf_mg_attn_decode_max_bf16", 128),
    affineTrap("tf_mg_attn_verify_bf16", 512),
    affineTrap("tf_mg_attn_verify_bf16_8w", 256),
    affineTrap("tf_mg_attn_verify_max_bf16", 512),
    affineTrap("tf_mg_attn_verify_max_bf16_8w", 256),
    affineTrap("tf_mg_attn_prefix_max", 32),
    affineTrap("tf_mg_attn_decode_bf16_qk", 128),
    affineTrap("tf_mg_attn_decode_max_bf16_qk", 128),
    affineTrap("tf_mg_attn_verify_bf16_qk", 512),
    affineTrap("tf_mg_attn_verify_bf16_8w_qk", 256),
    affineTrap("tf_mg_attn_verify_max_bf16_qk", 512),
    affineTrap("tf_mg_attn_verify_max_bf16_8w_qk", 256),
};

// Muse Glimmer vision tower (muse_glimmer/vision.hip) measured on gfx942 with the pinned compiler.
const muse_glimmer_vision = [_]Row{
    .{ .symbol = "tf_mgv_patch_proj", .usage = .{ .vgprs = 10, .sgprs = 26, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_pos_add", .usage = .{ .vgprs = 16, .sgprs = 24, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_layer_norm", .usage = .{ .vgprs = 36, .sgprs = 38, .lds = 32, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_qkv_rope", .usage = .{ .vgprs = 33, .sgprs = 37, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_residual", .usage = .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_bias_gelu", .usage = .{ .vgprs = 16, .sgprs = 18, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_gelu", .usage = .{ .vgprs = 18, .sgprs = 21, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_merge", .usage = .{ .vgprs = 26, .sgprs = 21, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_rms", .usage = .{ .vgprs = 34, .sgprs = 24, .lds = 32, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_mxfp8", .usage = .{ .vgprs = 56, .sgprs = 50, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_nvfp4", .usage = .{ .vgprs = 42, .sgprs = 47, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
    .{ .symbol = "tf_mgv_attention96", .usage = .{ .vgprs = 49, .sgprs = 46, .lds = 12288, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
};

// EXL3 2D-grid linear, compacted grouped MoE, and tiled plain_rows kernels on gfx942 (measured wave64, 0 spills).
const exl3_grouped_rows = [_]Row{
    .{ .symbol = "tf_exl3_rot_in_grouped", .usage = .{ .vgprs = 22, .sgprs = 36, .lds = 0, .private = 0, .wave = 64, .bound = 128 }, .agprs = 0 },
    .{ .symbol = "tf_exl3_linear_grid_k4_w4", .usage = .{ .vgprs = 304, .sgprs = 68, .lds = 2048, .private = 0, .wave = 64, .bound = 128 }, .agprs = 48 },
    .{ .symbol = "tf_exl3_linear_grid_k4_w8", .usage = .{ .vgprs = 312, .sgprs = 66, .lds = 4096, .private = 0, .wave = 64, .bound = 256 }, .agprs = 56 },
    .{ .symbol = "tf_exl3_linear_grid_k6_w4", .usage = .{ .vgprs = 308, .sgprs = 68, .lds = 3072, .private = 0, .wave = 64, .bound = 128 }, .agprs = 52 },
    .{ .symbol = "tf_exl3_linear_grid_k6_w8", .usage = .{ .vgprs = 314, .sgprs = 66, .lds = 6144, .private = 0, .wave = 64, .bound = 256 }, .agprs = 58 },
    .{ .symbol = "tf_exl3_linear_grid_k8_w4", .usage = .{ .vgprs = 308, .sgprs = 68, .lds = 4096, .private = 0, .wave = 64, .bound = 128 }, .agprs = 52 },
    .{ .symbol = "tf_exl3_linear_grid_k8_w8", .usage = .{ .vgprs = 314, .sgprs = 66, .lds = 8192, .private = 0, .wave = 64, .bound = 256 }, .agprs = 58 },
    .{ .symbol = "tf_exl3_linear_grid_k10_w4", .usage = .{ .vgprs = 312, .sgprs = 68, .lds = 5120, .private = 0, .wave = 64, .bound = 128 }, .agprs = 56 },
    .{ .symbol = "tf_exl3_linear_grid_k10_w8", .usage = .{ .vgprs = 318, .sgprs = 66, .lds = 10240, .private = 0, .wave = 64, .bound = 256 }, .agprs = 62 },
    .{ .symbol = "tf_exl3_linear_grid_k12_w4", .usage = .{ .vgprs = 312, .sgprs = 68, .lds = 6144, .private = 0, .wave = 64, .bound = 128 }, .agprs = 56 },
    .{ .symbol = "tf_exl3_linear_grid_k12_w8", .usage = .{ .vgprs = 320, .sgprs = 66, .lds = 12288, .private = 0, .wave = 64, .bound = 256 }, .agprs = 64 },
    .{ .symbol = "tf_exl3_linear_grid_k16_w4", .usage = .{ .vgprs = 316, .sgprs = 68, .lds = 8192, .private = 0, .wave = 64, .bound = 128 }, .agprs = 60 },
    .{ .symbol = "tf_exl3_linear_grid_k16_w8", .usage = .{ .vgprs = 322, .sgprs = 66, .lds = 16384, .private = 0, .wave = 64, .bound = 256 }, .agprs = 66 },
    .{ .symbol = "tf_exl3_linear_grouped_k4", .usage = .{ .vgprs = 290, .sgprs = 51, .lds = 2048, .private = 0, .wave = 64, .bound = 128 }, .agprs = 34 },
    .{ .symbol = "tf_exl3_linear_grouped_k6", .usage = .{ .vgprs = 294, .sgprs = 51, .lds = 3072, .private = 0, .wave = 64, .bound = 128 }, .agprs = 38 },
    .{ .symbol = "tf_exl3_linear_grouped_k8", .usage = .{ .vgprs = 294, .sgprs = 52, .lds = 4096, .private = 0, .wave = 64, .bound = 128 }, .agprs = 38 },
    .{ .symbol = "tf_exl3_linear_grouped_k10", .usage = .{ .vgprs = 298, .sgprs = 51, .lds = 5120, .private = 0, .wave = 64, .bound = 128 }, .agprs = 42 },
    .{ .symbol = "tf_exl3_linear_grouped_k12", .usage = .{ .vgprs = 300, .sgprs = 51, .lds = 6144, .private = 0, .wave = 64, .bound = 128 }, .agprs = 44 },
    .{ .symbol = "tf_exl3_linear_grouped_k16", .usage = .{ .vgprs = 302, .sgprs = 52, .lds = 8192, .private = 0, .wave = 64, .bound = 128 }, .agprs = 46 },
    .{ .symbol = "tf_exl3_plain_rows", .usage = .{ .vgprs = 28, .sgprs = 49, .lds = 0, .private = 0, .wave = 64, .bound = 256 }, .agprs = 0 },
};

fn affineTrap(symbol: []const u8, bound: u32) Row {
    return .{
        .symbol = symbol,
        .usage = .{ .vgprs = 0, .sgprs = 6, .wave = 64, .bound = bound, .served = false },
        .agprs = 0,
    };
}

pub fn find(symbol: []const u8) ?*const Row {
    for (&rows) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&affine_traps) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&sioq_traps) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&nv4_rows) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&mg_prefill_traps) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&draft_ext_traps) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&draft_wmma12_traps) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&mg_text_rows) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&muse_glimmer_vision) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    for (&exl3_grouped_rows) |*row| if (std.mem.eql(u8, symbol, row.symbol)) return row;
    return null;
}

pub fn validate() !void {
    const t = std.testing;
    try t.expectEqual(@as(usize, 955), rows.len);
    try t.expect(std.mem.indexOf(u8, compiler, "bdc35841c97ff51400273b91d7bc05c96e19c2d9") != null);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(measured, &hash, .{});
    try t.expectEqualStrings(source_sha256, &std.fmt.bytesToHex(hash, .lower));
    std.crypto.hash.sha2.Sha256.hash(compiler, &hash, .{});
    try t.expectEqualStrings(compiler_sha256, &std.fmt.bytesToHex(hash, .lower));
    var accumulator_rows: usize = 0;
    for (rows, 0..) |row, i| {
        try t.expectEqual(@as(u32, 64), row.usage.wave);
        try t.expect(row.usage.bound > 0 and row.usage.bound <= 1024);
        for (rows[0..i]) |before| try t.expect(!std.mem.eql(u8, row.symbol, before.symbol));
        if (row.agprs > 0) {
            accumulator_rows += 1;
            try t.expectEqual(@as(u32, 256), row.usage.vgprs - row.agprs);
        }
    }
    try t.expectEqual(@as(usize, 155), accumulator_rows);
    try t.expectEqual(@as(u32, 256), find("tf_ctl_bounded").?.usage.bound);
    try t.expectEqual(@as(u32, 40960), find("tf_ctl_big_lds").?.usage.lds);
}

/// These compiler-emitted trap bodies are unreachable through gfx942's no-WMMA / non-gfx12 capability row.
pub const unserved = [_][]const u8{
    affine_traps[0].symbol,
    affine_traps[1].symbol,
    affine_traps[2].symbol,
    "tf_tfq6_moe_prep_gu_a8",
    "tf_tfq6_moe_gu_a8_wmma_fused",
    "tf_tfq6_moe_down_a8_wmma_fused",
    "tf_fn_idx_scores_wmma_bf16",
    "tf_fn_idx_scores_small_wmma_bf16",
    "_ZN2tf4rocm17dense_wmma12_gemmINS0_7DotBF16ENS0_6W12GeoILi16ELi64ELi64ELi1ELi4EEEEEvNS0_6AffineE",
    "_ZN2tf4rocm17dense_wmma12_gemmINS0_7DotBF16ENS0_6W12GeoILi128ELi128ELi64ELi2ELi4EEEEEvNS0_6AffineE",
    "_ZN2tf4rocm22dense_wmma12_gemm_siluINS0_7DotBF16ENS0_6W12GeoILi16ELi64ELi64ELi1ELi2EEEEEvNS0_6AffineE",
    "_ZN2tf4rocm22dense_wmma12_gemm_siluINS0_7DotBF16ENS0_6W12GeoILi128ELi128ELi64ELi2ELi4EEEEEvNS0_6AffineE",
    "tf_ref_wmma12_k32",
    "_ZN2tf4rocm16affine_wmma_skewILi4EEEvNS0_6AffineE",
    "_ZN2tf4rocm16affine_wmma_skewILi8EEEvNS0_6AffineE",
    "tf_fn_sparse_vreg1_gate_f16",
    "tf_fn_sparse_vreg1_gate_bf16",
    "tf_fn_sparse_vreg1_gate_batch_f16",
    "tf_fn_sparse_vreg1_gate_batch_bf16",
    "tf_exl3_head_screen_pack",
    "tf_exl3_head_screen_m1",
    "tf_exl3_head_screen_m4",
    "tf_exl3_head_screen_m8",
    "tf_exl3_head_screen_w12",
    "tf_exl3_head_screen_w12_m32",
    "tf_exl3_head_screen_pick",
    "tf_exl3_head_screen_mark",
    "tf_exl3_head_screen_refine_m1",
    "tf_exl3_head_screen_refine_m4",
    "tf_exl3_head_screen_refine_m8",
    "tf_exl3_head_screen_refine_m16",
    "tf_exl3_head_screen_refine_m32",
    "tf_exl3_head_screen_argmax",
    "tf_exl3_hc_down_gates_w12f_bf16",
    "tf_exl3_hc_down_gates_w12f_f16",
    "tf_exl3_hc_down_gates_w12p_f16",
    "tf_exl3_hc_up_mix_rot_w12p_f16",
    "tf_exl3_m24_dense_f16_k12",
    "tf_exl3_m24_dense_f16_k8",
    "tf_exl3_m24_mm16_f16_group",
    "tf_exl3_m24_mm16_f16_group_m32",
    "tf_exl3_m24_mm16_f16_k12",
    "tf_exl3_m24_mm16_f16_k8",
    "tf_exl3_m24_mm16_f16_m32_k12",
    "tf_exl3_m24_mm16_f16_m32_k8",
    "tf_exl3_m24_mm16_f16_pr_group_m32",
    "tf_exl3_m24_mm16_f16_pr_group_m64",
    "tf_exl3_m24_mm16_f16_pr_m32_k12",
    "tf_exl3_m24_mm16_f16_pr_m32_k8",
    "tf_exl3_m24_mm16_f16_pr_m64_k12",
    "tf_exl3_m24_mm16_f16_pr_m64_k8",
    "tf_exl3_m24_mm16_list_k12",
    "tf_exl3_m24_mm16_list_k8",
    "tf_exl3_m24_moe_dn_f16_k12",
    "tf_exl3_m24_moe_dn_f16_k8",
    "tf_exl3_m24_moe_gu_f16_k12",
    "tf_exl3_m24_moe_gu_f16_k8",
    "tf_exl3_m24_prepack_f16_nb_group_k12",
    "tf_exl3_m24_prepack_f16_nb_group_k8",
    "tf_exl3_m24_rot_f16_group",
    "tf_hip_sioq_concat_cols_bf16",
    "tf_hip_sioq_f32_to_bf16",
    "tf_hip_sioq_fwht128_quant_i8_blk128",
    "tf_hip_sioq_fwht128_quant_i8_row",
    "tf_hip_sioq_hi6_lut64_decode_m1",
    "tf_hip_sioq_hi6_lut64_decode_m4",
    "tf_hip_sioq_hi6_lut64_decode_m8",
    "tf_hip_sioq_hi6_lut64_prefill",
    "tf_hip_sioq_hi6_unif_decode_m1",
    "tf_hip_sioq_hi6_unif_decode_m4",
    "tf_hip_sioq_hi6_unif_decode_m8",
    "tf_hip_sioq_hi6_unif_prefill",
    "tf_hip_sioq_hsq4_g16_decode_blk128_m1",
    "tf_hip_sioq_hsq4_g16_decode_blk128_m4",
    "tf_hip_sioq_hsq4_g16_decode_blk128_m8",
    "tf_hip_sioq_hsq4_g16_decode_m1",
    "tf_hip_sioq_hsq4_g16_decode_m4",
    "tf_hip_sioq_hsq4_g16_decode_m8",
    "tf_hip_sioq_hsq4_g16_moe_down",
    "tf_hip_sioq_hsq4_g16_moe_down_wmma",
    "tf_hip_sioq_hsq4_g16_moe_gu_silu",
    "tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma",
    "tf_hip_sioq_hsq4_g16_prefill",
    "tf_hip_sioq_hsq4_g16_prefill_blk128",
    nv4_rows[0].symbol,
    nv4_rows[1].symbol,
    nv4_rows[2].symbol,
    nv4_rows[3].symbol,
    nv4_rows[4].symbol,
    nv4_rows[5].symbol,
    nv4_rows[6].symbol,
    nv4_rows[7].symbol,
    mg_prefill_traps[0].symbol,
    mg_prefill_traps[1].symbol,
    mg_prefill_traps[2].symbol,
    mg_prefill_traps[3].symbol,
    "tf_draft_gather_batch",
    "tf_draft_ring_put_batch",
    "tf_draft_rms",
    "tf_draft_dyn_conv_rms",
    "tf_draft_dyn_conv_mask_rms",
    "tf_draft_qk_rope",
    "tf_draft_chain_probs",
    "tf_draft_bf16_gemm_16x64",
    "tf_draft_bf16_gemm_32x32_k128",
    "tf_draft_bf16_gemm_32x32_k256",
    "tf_draft_bf16_gemm_64x64",
    "tf_draft_bf16_gemm_64x64_k128",
    "tf_draft_bf16_gemm_128x64",
    "tf_draft_bf16_gemm_128x64_k128",
    "tf_draft_bf16_gemm_128x128",
    "tf_draft_bf16_gemm_16x16_wk8",
    "tf_draft_bf16_gemm_32x16_wk8",
    "tf_mg_qk_kv_row",
    "tf_mg_nv4_tail_r16",
    "tf_mg_nv4_tail_r32",
    "tf_mg_attn_prefill_bf16",
    "tf_mg_attn_decode_bf16",
    "tf_mg_attn_decode_max_bf16",
    "tf_mg_attn_verify_bf16",
    "tf_mg_attn_verify_bf16_8w",
    "tf_mg_attn_verify_max_bf16",
    "tf_mg_attn_verify_max_bf16_8w",
    "tf_mg_attn_prefix_max",
    "tf_mg_attn_decode_bf16_qk",
    "tf_mg_attn_decode_max_bf16_qk",
    "tf_mg_attn_verify_bf16_qk",
    "tf_mg_attn_verify_bf16_8w_qk",
    "tf_mg_attn_verify_max_bf16_qk",
    "tf_mg_attn_verify_max_bf16_8w_qk",
    "tf_affine_wmma12_m1_n1_g32",
    "tf_affine_wmma12_m1_n1_g64",
    "tf_affine_wmma12_m1_n1_g128",
    "tf_affine_wmma12_m1_n2_g32",
    "tf_affine_wmma12_m1_n2_g64",
    "tf_affine_wmma12_m1_n2_g128",
    "tf_affine_wmma12_m1_n4_g32",
    "tf_affine_wmma12_m1_n4_g64",
    "tf_affine_wmma12_m1_n4_g128",
    "tf_affine_wmma12_m2_n1_g32",
    "tf_affine_wmma12_m2_n1_g64",
    "tf_affine_wmma12_m2_n1_g128",
    "tf_affine_wmma12_m2_n2_g32",
    "tf_affine_wmma12_m2_n2_g64",
    "tf_affine_wmma12_m2_n2_g128",
    "tf_affine_wmma12_m2_n4_g32",
    "tf_affine_wmma12_m2_n4_g64",
    "tf_affine_wmma12_m2_n4_g128",
    "tf_affine_wmma12_m3_n1_g32",
    "tf_affine_wmma12_m3_n1_g64",
    "tf_affine_wmma12_m3_n1_g128",
    "tf_affine_wmma12_m4_n1_g32",
    "tf_affine_wmma12_m4_n1_g64",
    "tf_affine_wmma12_m4_n1_g128",
    "tf_affine_wmma12_m1_pair_g32",
    "tf_affine_wmma12_m1_pair_g64",
    "tf_affine_wmma12_m1_pair_g128",
    "tf_affine_wmma12_m2_pair_g32",
    "tf_affine_wmma12_m2_pair_g64",
    "tf_affine_wmma12_m2_pair_g128",
    "tf_affine_wmma12_m1_dynconv_g32",
    "tf_affine_wmma12_m1_dynconv_g64",
    "tf_affine_wmma12_m1_dynconv_g128",
    "tf_affine_wmma12_m1_rms_dynconv_g32",
    "tf_affine_wmma12_m1_rms_dynconv_g64",
    "tf_affine_wmma12_m1_rms_dynconv_g128",
    "tf_affine_wmma12_m1_n1_rms_dynconv_g32",
    "tf_affine_wmma12_m1_n1_rms_dynconv_g64",
    "tf_affine_wmma12_m1_n1_rms_dynconv_g128",
};

pub const Architecture = struct { name: []const u8, wave: u32, vector_total: u32, lds: u32, threads: u32 };
pub const architecture: Architecture = .{ .name = "gfx942", .wave = 64, .vector_total = 512, .lds = 64 * 1024, .threads = 1024 };

pub fn isUnserved(symbol: []const u8) bool {
    for (unserved) |name| if (std.mem.eql(u8, name, symbol)) return true;
    return false;
}

/// Native BF16 symbols use the existing non-RDNA2 spelling; the frozen four-chip symbol arrays stay unchanged.
pub fn launchSymbol(launch: limits.HipLaunch) []const u8 {
    return launch.symbolOn(1);
}

/// This compiler's VGPR count includes accumulator allocation above offset 256; retain both raw measurements.
pub fn problems(a: std.mem.Allocator, launch: limits.HipLaunch, row: Row, out: *std.ArrayList(u8)) !usize {
    var n: usize = 0;
    const at = .{ launch.name, architecture.name };
    if (row.usage.wave != architecture.wave) {
        try out.print(a, "{s} on {s}: expected native wave64\n", at);
        n += 1;
    }
    if (launch.threads == 0 or launch.threads > architecture.threads or launch.threads > row.usage.bound) {
        try out.print(a, "{s} on {s}: {d} threads exceed architecture or compiler bound {d}\n", at ++ .{ launch.threads, row.usage.bound });
        n += 1;
    }
    if (row.usage.vgprs == 0 or row.usage.vgprs > architecture.vector_total or row.agprs > row.usage.vgprs or
        (row.agprs > 0 and row.usage.vgprs - row.agprs != 256))
    {
        try out.print(a, "{s} on {s}: invalid compiler VGPR/AGPR allocation {d}/{d}\n", at ++ .{ row.usage.vgprs, row.agprs });
        n += 1;
    }
    const lds = @as(u64, row.usage.lds) + launch.dynamic;
    if (lds > architecture.lds) {
        try out.print(a, "{s} on {s}: {d} LDS bytes exceed 65536\n", at ++ .{lds});
        n += 1;
    }
    return n;
}

/// A missing symbol or an unexplained zero-register body is a failure; no generic N/A substitution is allowed.
pub fn check(a: std.mem.Allocator, list: anytype, quiet: bool) !usize {
    var n: usize = 0;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    for (list) |record| {
        const name = launchSymbol(record.launch);
        const row = find(name) orelse return error.MissingGfx942Measurement;
        if (isUnserved(name)) {
            if (row.usage.vgprs != 0 or row.agprs != 0) return error.Gfx942TrapChanged;
            continue;
        }
        n += try problems(a, record.launch, row.*, &out);
    }
    if (!quiet and out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}

test "gfx942 measured resources preserve all rows, raw fields and compiler identity" {
    try validate();
}
