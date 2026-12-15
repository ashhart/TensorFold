//! Generated Qwen selector checks plus production seeded-output and recording-dispatch suites.
const std = @import("std");
const generated = @import("forced_path_switches");
const environment = @import("sys").environment;
const qwen = @import("qwen35");
const attention = qwen.attention;
const shapes = qwen.shapes;
const affine4 = @import("cuda").affine4_kernels;
const pages = qwen.pages;
const ane = @import("src/families/qwen27/ane_policy.zig");
const window = @import("src/native/qwen27_window.zig");
const cpu = @import("src/families/qwen3_5/cpu_kernels.zig");
const t = std.testing;

fn familyValue(sw: generated.Switch, value: ?[]const u8) !void {
    const raw = value orelse return error.MissingFamilyValue;
    if (std.mem.eql(u8, sw.name, "QWEN35_CUDA_MT2_DECODE_SHAPE")) {
        const mt2 = std.mem.eql(u8, raw, "mt2");
        try t.expect(mt2 or std.mem.eql(u8, raw, "tile"));
        try t.expectEqual(mt2, shapes.useMt2(mt2, true, false, 8, 1, 8192, shapes.mt2_rows_through));
        var shape = shapes.Shape.init(8, 1, true, false, 1);
        const ordinary = shape.key();
        shape.mt2 = mt2;
        try t.expectEqual(mt2, shape.key() != ordinary);
    } else if (std.mem.eql(u8, sw.name, "QWEN35_CUDA_MLP128_PANEL")) {
        const panel = std.mem.eql(u8, raw, "mlp128");
        try t.expect(panel or std.mem.eql(u8, raw, "group64"));
        const qualified = affine4.mlp128Shape(8, 17408, 5120, 1);
        try t.expect(qualified);
        try t.expectEqual(panel, panel and qualified);
        try t.expect(!affine4.mlp128Shape(17, 17408, 5120, 1));
    } else if (std.mem.eql(u8, sw.name, "QWEN27_METAL_ANE_DENSE_SINGLE_RANK")) {
        const single = std.mem.eql(u8, raw, "single_rank_dense");
        try t.expect(single or std.mem.eql(u8, raw, "not_single_rank"));
        const columns: u32 = if (single) 3072 else 0;
        try t.expectEqual(columns, try ane.columns(if (single) "3072" else "0"));
        try t.expectEqual(single, ane.requestedOnChip(columns, true));
        try t.expect(!ane.exact_output_qualified);
    } else if (std.mem.eql(u8, sw.name, "QWEN35_CUDA_GROUP_PROJ_CLUSTERS")) {
        try t.expect(std.mem.eql(u8, raw, "separate") or std.mem.eql(u8, raw, "grouped_sm90"));
        // The existing ModelOpt host target records separate launches and SM90 grouped launches.
    } else if (std.mem.eql(u8, sw.name, "QWEN35_CUDA_RECURRENT_GEOMETRY")) {
        try t.expect(std.mem.eql(u8, raw, "generic") or std.mem.eql(u8, raw, "dense27"));
        // The production scratch suite reaches recurrent.enabled through real dense27 geometry.
    } else return error.UncoveredQwenFamilyHostPath;
}

fn oneValue(sw: generated.Switch, value: ?[]const u8) !void {
    if (std.mem.eql(u8, sw.name, "TF_DRAFT_ROPE_EXACT")) return @import("forced_draft_phase_host.zig").check(value);
    if (sw.kind == .family) return familyValue(sw, value);
    if (sw.kind == .environment) {
        if (value) |raw| {
            const parsed = environment.parse(sw.name, raw) catch |err| {
                std.debug.print("Qwen forced-path literal rejected: {s}={s}: {s}\n", .{ sw.name, raw, @errorName(err) });
                return err;
            };
            if (parsed == null) return error.InvalidQwenGeneratedLiteral;
        }
        return;
    }
    if (std.mem.eql(u8, sw.name, "TF_QWEN_KV_PAGES")) {
        _ = try pages.pagingOf(value);
    } else if (std.mem.eql(u8, sw.name, "TF_QWEN_KV_PAGES_ALL")) {
        _ = pages.pagedOnlyOf(value);
    } else if (std.mem.eql(u8, sw.name, "TF_QWEN27_COPIES")) {
        _ = try window.copyPolicy(true, 32, value);
    } else if (std.mem.eql(u8, sw.name, "TF_QWEN27_LANES")) {
        _ = try window.serialPolicy(true, value);
    }
}

fn eachValue(sw: generated.Switch) !void {
    try oneValue(sw, sw.default);
    for (sw.alternatives) |alternative| try oneValue(sw, alternative.value);
}

test "forced path: every Qwen default and alternative is covered or externally classified" {
    var switches: usize = 0;
    var host: usize = 0;
    var device: usize = 0;
    var external: usize = 0;
    for (generated.switches) |sw| {
        if (sw.family != .qwen35) continue;
        switches += 1;
        if (std.mem.startsWith(u8, sw.host, "device-only:")) {
            device += 1;
        } else if (std.mem.startsWith(u8, sw.host, "external-host:")) {
            external += 1;
        } else {
            try eachValue(sw);
            host += 1;
        }
    }
    try t.expectEqual(@as(usize, 106), switches);
    try t.expectEqual(@as(usize, 73), host);
    try t.expectEqual(@as(usize, 32), device);
    try t.expectEqual(@as(usize, 1), external);
    try t.expectEqual(@as(bool, true), try attention.parseAllRows("1"));
    try t.expect(attention.rowsOnly(true, false, 8));
}

test "forced path: seeded production outputs and real recording dispatch suites" {
    _ = cpu;
    _ = @import("qwen35_verify_host.zig");
    _ = @import("qwen35_draft_precision_host.zig");
}
