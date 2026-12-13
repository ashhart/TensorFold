//! Compiler-bound CDNA3 measurements, separate from the four frozen RDNA resource tables.
const std = @import("std");
const limits = @import("limits.zig");
pub const compiler = @embedFile("measurements/gfx942-compiler.txt");
pub const measured = @embedFile("measurements/gfx942-clang24.tsv");
pub const compiler_sha256 = "c8afd5470294b9ad1146739d9f9773e390a56dc32a0ef86cf7b5cc689b9f612f";
pub const source_sha256 = "1222884e241142d7bb59e9a28598f5715fb5dab43c8ca957e94445663447b767";
pub const Row = struct { symbol: []const u8, usage: limits.HipUsage, agprs: u32 };
pub const rows = parse();

fn parse() [1009]Row {
    @setEvalBranchQuota(2_000_000);
    var result: [1009]Row = undefined;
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
    try t.expectEqual(@as(usize, 1009), rows.len);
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
    "tf_exl3_hc_up_mix_rot_fp8_f16",
    "tf_exl3_hc_up_mix_rot_fp8_bf16",
    "tf_exl3_hc_up_mix_rot_w12_fp8_f16",
    "tf_exl3_hc_up_mix_rot_w12_fp8_bf16",
    "tf_exl3_router_select",
    "tf_exl3_router_select_bf16",
    "tf_exl3_plain_w12_128",
    "tf_exl3_plain_w12_64",
    "tf_exl3_gnorm_rot_in_fp8",
    "tf_exl3_attn_gate_rot_in_fp8",
    "tf_exl3_hc_down_gates_w12f_f16",
    "tf_exl3_hc_down_gates_w12f_bf16",
    "tf_exl3_hc_down_gates_w12p_f16",
    "tf_exl3_hc_up_mix_rot_w12p_f16",
    "tf_exl3_hc_up_mix_rot_w12p_fp8_f16",
    "tf_exl3_m24_dense_f16_k8",
    "tf_exl3_m24_dense_f16_k12",
    "tf_exl3_m24_moe_gu_f16_k8",
    "tf_exl3_m24_moe_gu_f16_k12",
    "tf_exl3_m24_moe_dn_f16_k8",
    "tf_exl3_m24_moe_dn_f16_k12",
    "tf_exl3_m24_dense_i8_k8",
    "tf_exl3_m24_dense_i8_k12",
    "tf_exl3_m24_moe_gu_i8_k8",
    "tf_exl3_m24_moe_gu_i8_k12",
    "tf_exl3_m24_moe_dn_i8_k8",
    "tf_exl3_m24_moe_dn_i8_k12",
    "tf_exl3_m24_mm16_f16_k8",
    "tf_exl3_m24_mm16_f16_k12",
    "tf_exl3_m24_mm16_f16_m32_k8",
    "tf_exl3_m24_mm16_f16_m32_k12",
    "tf_exl3_m24_mm16_f16_group",
    "tf_exl3_m24_mm16_f16_group_m32",
    "tf_exl3_m24_mm16_list_k8",
    "tf_exl3_m24_mm16_list_k12",
    "tf_exl3_m24_dec_i8_k8",
    "tf_exl3_m24_dec_i8_k12",
    "tf_exl3_m24_dec_i8_m32_k8",
    "tf_exl3_m24_dec_i8_m32_k12",
    "tf_exl3_m24_dec_i8_group_k8",
    "tf_exl3_m24_dec_i8_group_k12",
    "tf_exl3_m24_dec_i8_group_m32_k8",
    "tf_exl3_m24_dec_i8_group_m32_k12",
    "tf_exl3_m24_dec_i8_gnorm_k8",
    "tf_exl3_m24_dec_i8_gnorm_k12",
    "tf_exl3_m24_dec_i8_gnorm_m32_k8",
    "tf_exl3_m24_dec_i8_gnorm_m32_k12",
    "tf_exl3_m24_rot_q128_group",
    "tf_exl3_m24_gnorm_rot_q128",
    "tf_exl3_m24_dec_i8_pr_m32_k8",
    "tf_exl3_m24_dec_i8_pr_m32_k12",
    "tf_exl3_m24_dec_i8_pr_m64_k8",
    "tf_exl3_m24_dec_i8_pr_m64_k12",
    "tf_exl3_m24_dec_i8_pr_group_m32_k8",
    "tf_exl3_m24_dec_i8_pr_group_m32_k12",
    "tf_exl3_m24_dec_i8_pr_group_m64_k8",
    "tf_exl3_m24_dec_i8_pr_group_m64_k12",
    "tf_exl3_m24_rot_f16_group",
    "tf_exl3_m24_mm16_f16_pr_m32_k8",
    "tf_exl3_m24_mm16_f16_pr_m32_k12",
    "tf_exl3_m24_mm16_f16_pr_m64_k8",
    "tf_exl3_m24_mm16_f16_pr_m64_k12",
    "tf_exl3_m24_mm16_f16_pr_group_m32",
    "tf_exl3_m24_mm16_f16_pr_group_m64",
    "tf_exl3_m24_dec_i8_gdn_k8",
    "tf_exl3_m24_dec_i8_gdn_k8_f16",
    "tf_exl3_m24_dec_i8_gdn_k12",
    "tf_exl3_m24_dec_i8_gdn_k12_f16",
    "tf_exl3_m24_moe_dec_gu_i8_k8",
    "tf_exl3_m24_moe_dec_gu_i8_k12",
    "tf_exl3_m24_moe_dec_gu_i8_mix",
    "tf_exl3_m24_moe_dec_dn_i8_k8",
    "tf_exl3_m24_moe_dec_dn_i8_k12",
    "tf_exl3_m24_moe_dec_dn_i8_mix",
    "tf_exl3_m24_moe_dec_gudn_i8_k8",
    "tf_exl3_m24_moe_dec_gudn_i8_k12",
    "tf_exl3_m24_moe_dec_gudn_i8_mix",
    "tf_exl3_m24_prepack_nb_group_k8",
    "tf_exl3_m24_prepack_nb_group_k12",
    "tf_exl3_m24_prepack_f16_nb_group_k8",
    "tf_exl3_m24_prepack_f16_nb_group_k12",
    "tf_exl3_m24_dense_i8_wide",
    "tf_exl3_m24_dense_i8_group_wide",
    "tf_exl3_m24_dense_hc_i8_wide",
    "tf_exl3_m24_dense_i8_nb128",
    "tf_exl3_m24_dense_i8_group_nb128",
    "tf_exl3_m24_moe_gu_split_i8_k8",
    "tf_exl3_m24_moe_gu_split_i8_k12",
    "tf_exl3_m24_moe_dn_i8_q_k8",
    "tf_exl3_m24_moe_dn_i8_q_k12",
    "tf_exl3_m24_moe_dn_acc_i8_k8",
    "tf_exl3_m24_moe_dn_acc_i8_k12",
    "tf_exl3_m24_moe_silu_rot_in_bf16",
    "tf_exl3_m24_moe_gu_fused_i8_k8",
    "tf_exl3_hc_down_i8_n128_bf16",
    "tf_exl3_hc_down_i8_n128_f16",
    "tf_exl3_hc_down_i8_n128_diag",
    "tf_exl3_hc_down_i8_n256_bf16",
    "tf_exl3_hc_down_i8_n256_f16",
    "tf_exl3_hc_down_i8_n256_diag",
    "tf_exl3_hc_down_i8_m64_bf16",
    "tf_exl3_hc_down_i8_m64_f16",
    "tf_exl3_hc_down_i8_m64_diag",
    "tf_exl3_hc_up_i8_qact_bf16",
    "tf_exl3_hc_up_i8_qact_f16",
    "tf_exl3_hc_up_i8_qact_diag",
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
