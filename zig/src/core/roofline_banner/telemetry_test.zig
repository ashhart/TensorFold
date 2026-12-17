const std = @import("std");
const rb = @import("root.zig");
const eq = std.testing.expectEqual;
const expect = std.testing.expect;
const allocator = std.testing.allocator;

fn aggregateResult() !rb.RooflineResult {
    const hw = try (try rb.HardwareSpec.custom("GPU", 100)).withPeakTflops(1);
    const aggregate = try rb.aggregateDevices(&.{ hw, hw }, .{});
    return rb.computeRoofline(aggregate.hardware, .{
        .dense_projection_params = 1_000_000_000,
        .avg_bpw_milli = 8000,
        .flops_per_token = 100_000_000_000,
    }, 0, 10000);
}

test "aggregate compute and cold-start telemetry round-trip with explicit limiting labels" {
    const input = rb.BannerInput{ .result = try aggregateResult(), .cold_start = .{
        .checkpoint_bytes = 100_000_000_000,
        .storage_bw_bytes_per_sec = 500_000_000,
    } };
    const line = try rb.formatSingleLineAlloc(allocator, input);
    defer allocator.free(line);
    try std.testing.expectEqualStrings(
        "10.0 tok/s (50.0% of Aggregate 200 GB/s compute_bound roofline ceiling)" ++
            " | Load cold ETA 200.000s [sata_slow]",
        line,
    );
    const json = try rb.formatJsonAlloc(allocator, input);
    defer allocator.free(json);
    const repeat = try rb.formatJsonAlloc(allocator, input);
    defer allocator.free(repeat);
    try std.testing.expectEqualStrings(json, repeat);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings(line, root.get("banner").?.string);
    try eq(@as(i64, 2), root.get("schema_version").?.integer);
    try eq(@as(i64, 200000), root.get("bandwidth_tok_s_milli").?.integer);
    try eq(@as(i64, 20000), root.get("roofline").?.object.get("roofline_tok_s_milli").?.integer);
    try eq(@as(i64, 5000), root.get("roofline").?.object.get("efficiency_bps").?.integer);
    const compute = root.get("compute").?.object;
    try std.testing.expectEqualStrings("compute_bound", compute.get("regime").?.string);
    try eq(@as(i64, 2_000_000_000_000), compute.get("peak_flops_per_sec").?.integer);
    try eq(@as(f64, 2), compute.get("peak_tflops").?.float);
    try eq(@as(i64, 100_000_000_000), compute.get("flops_per_token").?.integer);
    try eq(@as(i64, 20000), compute.get("compute_tok_s_milli").?.integer);
    const intensity = compute.get("arithmetic_intensity").?.object;
    try eq(@as(i64, 100_000_000_000), intensity.get("numerator").?.integer);
    try eq(@as(i64, 1_000_000_000), intensity.get("denominator").?.integer);
    const ridge = compute.get("ridge_point").?.object;
    try eq(@as(i64, 2_000_000_000_000), ridge.get("numerator").?.integer);
    try eq(@as(i64, 200_000_000_000), ridge.get("denominator").?.integer);
    const cold = root.get("cold_start").?.object;
    try std.testing.expectEqualStrings("cold", cold.get("state").?.string);
    try eq(@as(i64, 100_000_000_000), cold.get("checkpoint_bytes").?.integer);
    try eq(@as(i64, 0), cold.get("loaded_bytes").?.integer);
    try eq(@as(i64, 100_000_000_000), cold.get("remaining_bytes").?.integer);
    try eq(@as(i64, 500_000_000), cold.get("storage_bw_bytes_per_sec").?.integer);
    try eq(@as(i64, 200000), cold.get("eta_ms").?.integer);
    try std.testing.expectEqualStrings("sata_slow", cold.get("warning_tier").?.string);
}

test "every cold-start state and warning is rendered in both formats with unavailable values explicit" {
    const result = try aggregateResult();
    const cases = [_]rb.ColdStartInput{
        .{ .checkpoint_bytes = 100, .storage_bw_bytes_per_sec = 2_000_000_000 },
        .{ .checkpoint_bytes = 100, .storage_bw_bytes_per_sec = 500_000_000 },
        .{ .checkpoint_bytes = 100, .storage_bw_bytes_per_sec = 100_000_000 },
        .{ .checkpoint_bytes = 100 },
        .{ .checkpoint_bytes = 100, .loaded_bytes = 100 },
        .{ .checkpoint_bytes = 100, .warm = true, .storage_bw_bytes_per_sec = 1 },
    };
    const labels = [_]?[]const u8{ "nvme_ok", "sata_slow", "hdd_critical", null, null, null };
    for (cases, labels) |load, label| {
        const input = rb.BannerInput{ .result = result, .cold_start = load };
        const line = try rb.formatSingleLineAlloc(allocator, input);
        defer allocator.free(line);
        const json = try rb.formatJsonAlloc(allocator, input);
        defer allocator.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
        defer parsed.deinit();
        const obj = parsed.value.object.get("cold_start").?.object;
        try std.testing.expectEqualStrings(line, parsed.value.object.get("banner").?.string);
        if (label) |tier| {
            try std.testing.expectEqualStrings(tier, obj.get("warning_tier").?.string);
            try expect(std.mem.indexOf(u8, line, tier) != null);
        } else {
            try expect(obj.get("warning_tier").? == .null);
            try expect(std.mem.indexOf(u8, line, "sata_slow") == null);
            try expect(std.mem.indexOf(u8, line, "hdd_critical") == null);
        }
        if (load.storage_bw_bytes_per_sec == null and load.loaded_bytes == 0) {
            try expect(obj.get("eta_ms").? == .null);
            try expect(std.mem.indexOf(u8, line, "ETA unknown") != null);
        }
    }
    const unavailable = try rb.computeRoofline(try rb.HardwareSpec.custom("Memory", 1), .{
        .dense_projection_params = 1,
        .avg_bpw_milli = 8000,
    }, 0, 0);
    const json = try rb.formatJsonAlloc(allocator, .{ .result = unavailable });
    defer allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    try expect(parsed.value.object.get("compute").? == .null);
    try expect(parsed.value.object.get("cold_start").? == .null);
}

test "resource telemetry bounded buffers and checkAllAllocationFailures including sealed claims" {
    const result = try aggregateResult();
    const claim = try rb.AutoTuneClaim.sealExact("exact-resource-profile", 100, 200, @splat(1));
    const Runner = struct {
        fn run(alloc: std.mem.Allocator, input: rb.BannerInput) !void {
            const line = try rb.formatSingleLineAlloc(alloc, input);
            defer alloc.free(line);
            const json = try rb.formatJsonAlloc(alloc, input);
            defer alloc.free(json);
            try expect(line.len > 0 and json.len > line.len);
        }
    };
    for ([_]?u64{ 2_000_000_000, 500_000_000, 100_000_000, null }) |rate| {
        const input = rb.BannerInput{ .result = result, .auto_tune = claim, .cold_start = .{
            .checkpoint_bytes = 100_000_000_000,
            .storage_bw_bytes_per_sec = rate,
        } };
        try std.testing.checkAllAllocationFailures(allocator, Runner.run, .{input});
        const line = try rb.formatSingleLineAlloc(allocator, input);
        defer allocator.free(line);
        const json = try rb.formatJsonAlloc(allocator, input);
        defer allocator.free(json);
        var line_buffer: [1024]u8 = undefined;
        var json_buffer: [4096]u8 = undefined;
        try expect(line.len < line_buffer.len and json.len < json_buffer.len);
        for (0..line.len) |len| {
            try std.testing.expectError(error.NoSpaceLeft, rb.formatSingleLineBuf(line_buffer[0..len], input));
        }
        for (0..json.len) |len| {
            try std.testing.expectError(error.NoSpaceLeft, rb.formatJsonBuf(json_buffer[0..len], input));
        }
        try std.testing.expectEqualStrings(line, try rb.formatSingleLineBuf(line_buffer[0..line.len], input));
        try std.testing.expectEqualStrings(json, try rb.formatJsonBuf(json_buffer[0..json.len], input));
    }
    const invalid = rb.BannerInput{ .result = result, .cold_start = .{ .checkpoint_bytes = 1, .loaded_bytes = 2 } };
    var buffer: [4096]u8 = undefined;
    try std.testing.expectError(error.InvalidProgress, rb.formatSingleLineBuf(&buffer, invalid));
    try std.testing.expectError(error.InvalidProgress, rb.formatJsonBuf(&buffer, invalid));
    try std.testing.expectError(error.InvalidProgress, rb.formatSingleLineAlloc(allocator, invalid));
    try std.testing.expectError(error.InvalidProgress, rb.formatJsonAlloc(allocator, invalid));
}
