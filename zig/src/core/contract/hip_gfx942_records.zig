//! Compiler-bound CDNA3 measurements, separate from the four frozen RDNA resource tables.
const std = @import("std");
const limits = @import("limits.zig");
pub const compiler = @embedFile("measurements/gfx942-compiler.txt");
pub const measured = @embedFile("measurements/gfx942-clang24.tsv");
pub const compiler_sha256 = "c8afd5470294b9ad1146739d9f9773e390a56dc32a0ef86cf7b5cc689b9f612f";
pub const source_sha256 = "e54e9243e9cb5212ab022a913a523329742c8ba7e5c9aab585c8d654bf7bf59a";
pub const Row = struct { symbol: []const u8, usage: limits.HipUsage, agprs: u32 };
pub const rows = parse();

fn parse() [1065]Row {
    @setEvalBranchQuota(2_000_000);
    var result: [1065]Row = undefined;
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
    return null;
}

pub fn validate() !void {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1065), rows.len);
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
    try t.expectEqual(@as(usize, 143), accumulator_rows);
    try t.expectEqual(@as(u32, 256), find("tf_ctl_bounded").?.usage.bound);
    try t.expectEqual(@as(u32, 40960), find("tf_ctl_big_lds").?.usage.lds);
}

/// These compiler-emitted trap bodies are unreachable through gfx942’s no-WMMA capability row.
pub const unserved = [_][]const u8{
    affine_traps[0].symbol,
    affine_traps[1].symbol,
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
    "tf_fn_qk_rope_q16_f16",
    "tf_fn_qk_rope_q16_bf16",
    "tf_fn_pack_q16_f16",
    "tf_fn_pack_q16_bf16",
    "tf_fn_idx_prefill_wmma12_f16",
    "tf_fn_idx_prefill_wmma12_bf16",
    "tf_fn_idx_keys_wmma12_f16",
    "tf_fn_idx_keys_wmma12_bf16",
    "tf_fn_idx_keys_select_f16",
    "tf_fn_idx_keys_select_bf16",
    "tf_fn_dense_attn_wmma12_f16",
    "tf_fn_dense_attn_wmma12_bf16",
    "tf_fn_sparse_attn_wmma12_f16",
    "tf_fn_sparse_attn_wmma12_bf16",
    "tf_fn_sparse_attn_wmma12_dual_bf16",
    "tf_fn_sparse_pair_wmma12_f16",
    "tf_fn_sparse_pair_wmma12_bf16",
    "tf_fn_cluster_rows",
    "tf_fn_build_union8",
    "tf_fn_sparse_union8_wmma12_f16",
    "tf_fn_sparse_union8_wmma12_bf16",
    "tf_fn_quant_q_fp8_f16",
    "tf_fn_quant_q_fp8_bf16",
    "tf_fn_quant_kv_fp8_f16",
    "tf_fn_quant_kv_fp8_bf16",
    "tf_fn_sparse_union8_wmma12_fp8_f16",
    "tf_fn_sparse_union8_wmma12_fp8_bf16",
    "tf_gdn_wy_prep",
    "tf_gdn_wy_rec",
    "tf_gdn_wy_rec_f16",
    "tf_gdn_wy_rec_rot",
    "tf_gdn_wy_rec_rot_f16",
    "tf_exl3_dense_fused_wide",
    "tf_exl3_w4a8_dense_group_k10",
    "tf_exl3_w4a8_dense_group_k12",
    "tf_exl3_w4a8_dense_group_k16",
    "tf_exl3_w4a8_dense_group_k4",
    "tf_exl3_w4a8_dense_group_k6",
    "tf_exl3_w4a8_dense_group_k8",
    "tf_exl3_w4a8_dense_k10",
    "tf_exl3_w4a8_dense_k12",
    "tf_exl3_w4a8_dense_k16",
    "tf_exl3_w4a8_dense_k4",
    "tf_exl3_w4a8_dense_k6",
    "tf_exl3_w4a8_dense_k8",
    "tf_exl3_w4a8_moe_down_acc_k10",
    "tf_exl3_w4a8_moe_down_acc_k8",
    "tf_exl3_w4a8_moe_down_k10",
    "tf_exl3_w4a8_moe_down_k12",
    "tf_exl3_w4a8_moe_down_k16",
    "tf_exl3_w4a8_moe_down_k4",
    "tf_exl3_w4a8_moe_down_k6",
    "tf_exl3_w4a8_moe_down_k8",
    "tf_exl3_w4a8_moe_gateup_k10",
    "tf_exl3_w4a8_moe_gateup_k12",
    "tf_exl3_w4a8_moe_gateup_k16",
    "tf_exl3_w4a8_moe_gateup_k4",
    "tf_exl3_w4a8_moe_gateup_k6",
    "tf_exl3_w4a8_moe_gateup_k8",
    "tf_exl3_w4a8_moe_gateup_split_k10",
    "tf_exl3_w4a8_moe_gateup_split_k12",
    "tf_exl3_w4a8_moe_gateup_split_k16",
    "tf_exl3_w4a8_moe_gateup_split_k4",
    "tf_exl3_w4a8_moe_gateup_split_k6",
    "tf_exl3_w4a8_moe_gateup_split_k8",
    "tf_exl3_f16_dense_group_wide",
    "tf_exl3_f16_prepack_nb_group_k10",
    "tf_exl3_f16_prepack_nb_group_k12",
    "tf_exl3_f16_prepack_nb_group_k16",
    "tf_exl3_f16_prepack_nb_group_k4",
    "tf_exl3_f16_prepack_nb_group_k6",
    "tf_exl3_f16_prepack_nb_group_k8",
    "tf_exl3_w4a8_prepack_nb_group_k10",
    "tf_exl3_w4a8_prepack_nb_group_k12",
    "tf_exl3_w4a8_prepack_nb_group_k16",
    "tf_exl3_w4a8_prepack_nb_group_k4",
    "tf_exl3_w4a8_prepack_nb_group_k6",
    "tf_exl3_w4a8_prepack_nb_group_k8",
    "tf_exl3_w4a8_ptw1_dense_group_k10",
    "tf_exl3_w4a8_ptw1_dense_group_k12",
    "tf_exl3_w4a8_ptw1_dense_group_k16",
    "tf_exl3_w4a8_ptw1_dense_group_k4",
    "tf_exl3_w4a8_ptw1_dense_group_k6",
    "tf_exl3_w4a8_ptw1_dense_group_k8",
    "tf_exl3_w4a8_ptw1_dense_group_nb128",
    "tf_exl3_w4a8_ptw1_dense_group_pre",
    "tf_exl3_w4a8_ptw1_dense_group_wide",
    "tf_exl3_w4a8_ptw1_dense_hc_k10",
    "tf_exl3_w4a8_ptw1_dense_hc_k12",
    "tf_exl3_w4a8_ptw1_dense_hc_k16",
    "tf_exl3_w4a8_ptw1_dense_hc_k4",
    "tf_exl3_w4a8_ptw1_dense_hc_k6",
    "tf_exl3_w4a8_ptw1_dense_hc_k8",
    "tf_exl3_w4a8_ptw1_dense_hc_pre",
    "tf_exl3_w4a8_ptw1_dense_hc_wide",
    "tf_exl3_w4a8_ptw1_dense_k10",
    "tf_exl3_w4a8_ptw1_dense_k12",
    "tf_exl3_w4a8_ptw1_dense_k16",
    "tf_exl3_w4a8_ptw1_dense_k4",
    "tf_exl3_w4a8_ptw1_dense_k6",
    "tf_exl3_w4a8_ptw1_dense_k8",
    "tf_exl3_w4a8_ptw1_dense_nb128",
    "tf_exl3_w4a8_ptw1_dense_pre",
    "tf_exl3_w4a8_ptw1_dense_wide",
    "tf_exl3_dense_fp8_k10",
    "tf_exl3_dense_fp8_k12",
    "tf_exl3_dense_fp8_k16",
    "tf_exl3_dense_fp8_k4",
    "tf_exl3_dense_fp8_k6",
    "tf_exl3_dense_fp8_k8",
    "tf_exl3_dense_fused_fp8_k10",
    "tf_exl3_dense_fused_fp8_k12",
    "tf_exl3_dense_fused_fp8_k16",
    "tf_exl3_dense_fused_fp8_k4",
    "tf_exl3_dense_fused_fp8_k6",
    "tf_exl3_dense_fused_fp8_k8",
    "tf_exl3_dense_group_fp8_k10",
    "tf_exl3_dense_group_fp8_k12",
    "tf_exl3_dense_group_fp8_k16",
    "tf_exl3_dense_group_fp8_k4",
    "tf_exl3_dense_group_fp8_k6",
    "tf_exl3_dense_group_fp8_k8",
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
