//! Regression coverage for Unicode storage, exactness prefixes, and exact wide TTFT totals.
const std = @import("std");
const hud = @import("root.zig");

fn checkJsonStrings(snap: hud.HudSnapshot, model: []const u8, quant: []const u8) !void {
    var buf: [8192]u8 = undefined;
    const fixed = try hud.formatJsonBuf(&buf, snap);
    _ = try std.unicode.Utf8View.init(fixed);
    const allocated = try hud.formatJsonAlloc(std.testing.allocator, snap);
    defer std.testing.allocator.free(allocated);
    try std.testing.expectEqualStrings(fixed, allocated);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixed, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(model, parsed.value.object.get("model").?.string);
    try std.testing.expectEqualStrings(quant, parsed.value.object.get("quant_format").?.string);
}

test "bounded UTF-8 storage preserves code-point boundaries" {
    var agg = hud.HudAggregator.init(.bit_exact_default);
    const model = @as([127]u8, @splat('a')) ++ "é";
    const quant = @as([15]u8, @splat('Q')) ++ "é";
    agg.setModel(model);
    agg.setQuantFormat(quant);
    try std.testing.expectEqualStrings(&@as([127]u8, @splat('a')), agg.modelSlice());
    try std.testing.expectEqualStrings(&@as([15]u8, @splat('Q')), agg.quantFormatSlice());
    try checkJsonStrings(agg.snapshot(), &@as([127]u8, @splat('a')), &@as([15]u8, @splat('Q')));
    for ([_][]const u8{ "é", "€", "😀" }) |cp| {
        var name: [132]u8 = @splat('a');
        for (0..cp.len) |spare| {
            const start = 128 - spare;
            @memcpy(name[start .. start + cp.len], cp);
            agg.setModel(name[0 .. start + cp.len]);
            try std.testing.expectEqualStrings(name[0..start], agg.modelSlice());
        }
        @memcpy(name[128 - cp.len .. 128], cp);
        agg.setModel(name[0..128]);
        try std.testing.expectEqualStrings(name[0..128], agg.modelSlice());
    }
}

test "direct JSON strings replace malformed UTF-8 consistently" {
    const cases = [_]struct { raw: []const u8, clean: []const u8 }{
        .{ .raw = "\xff", .clean = "�" },
        .{ .raw = "a\xc3", .clean = "a�" },
        .{ .raw = "\x80\xbf", .clean = "��" },
        .{ .raw = "\xc0\xaf", .clean = "��" },
        .{ .raw = "\xed\xa0\x80", .clean = "���" },
        .{ .raw = "\xf4\x90\x80\x80", .clean = "����" },
        .{ .raw = "\xe2(\xa1", .clean = "�(�" },
        .{ .raw = "é😀\n\"\\", .clean = "é😀\n\"\\" },
    };
    for (cases) |case| {
        try checkJsonStrings(.{ .model = case.raw, .quant_format = case.raw }, case.clean, case.clean);
        var agg = hud.HudAggregator.init(.bit_exact_default);
        agg.setModel(case.raw);
        agg.setQuantFormat(case.raw);
        try std.testing.expectEqualStrings(case.clean, agg.modelSlice());
        try std.testing.expectEqualStrings(case.clean, agg.quantFormatSlice());
        try checkJsonStrings(agg.snapshot(), case.clean, case.clean);
    }
}

fn checkPrefix(snap: hud.HudSnapshot, expected: ?[]const u8) !void {
    var json_buf: [4096]u8 = undefined;
    var term_buf: [512]u8 = undefined;
    const json = try hud.formatJsonBuf(&json_buf, snap);
    _ = try std.unicode.Utf8View.init(json);
    const allocated = try hud.formatJsonAlloc(std.testing.allocator, snap);
    defer std.testing.allocator.free(allocated);
    try std.testing.expectEqualStrings(json, allocated);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    const exactness = parsed.value.object.get("exactness").?.object;
    try std.testing.expectEqualStrings("opt_in_guarded", exactness.get("status").?.string);
    const terminal = try hud.formatTerminalBuf(&term_buf, snap);
    const term_alloc = try hud.formatTerminalAlloc(std.testing.allocator, snap);
    defer std.testing.allocator.free(term_alloc);
    try std.testing.expectEqualStrings(terminal, term_alloc);
    if (expected) |prefix| {
        try std.testing.expectEqualStrings(prefix, exactness.get("profile_prefix").?.string);
        try std.testing.expect(std.mem.endsWith(u8, terminal, prefix));
    } else {
        try std.testing.expect(exactness.get("profile_prefix").? == .null);
        try std.testing.expect(std.mem.endsWith(u8, terminal, " | opt-in"));
    }
    try std.testing.expect(std.mem.indexOfAny(u8, terminal, "\r\n") == null);
}

test "invalid profile prefixes have JSON and terminal parity at every boundary" {
    const invalid = [_]hud.ProfilePrefix{
        "zzzzzzzz".*,
        .{ '\n', '\r', '"', '\\', 0, 1, 2, 3 },
        @splat(0xff),
    };
    for (invalid) |prefix| {
        const exactness: hud.ExactnessStatus = .{ .opt_in_guarded = prefix };
        const raw = hud.ResidencySnapshot{ .exactness = exactness };
        try checkPrefix(.{ .residency = raw }, null);
        try std.testing.expect(raw.sanitized().exactness.opt_in_guarded == null);
        var agg = hud.HudAggregator.init(exactness);
        try checkPrefix(agg.snapshot(), null);
        agg.setExactness(exactness);
        try checkPrefix(agg.snapshot(), null);
        agg.recordResidencyTick(raw);
        try checkPrefix(agg.snapshot(), null);
    }
    const upper: hud.ExactnessStatus = .{ .opt_in_guarded = "DeAdBeEf".* };
    try checkPrefix(.{ .residency = .{ .exactness = upper } }, "deadbeef");
    try std.testing.expect(!hud.residency.isHexPrefix(&"DeAdBeEf".*));
    try std.testing.expect(hud.residency.isHexPrefix(&"deadbeef".*));
}

fn wideSample() hud.TtftSample {
    const m = std.math.maxInt(u64);
    return .{ .queue_wait_ns = m, .cache_restore_ns = m, .prefill_compute_ns = m, .first_decode_ns = m };
}

test "wide TTFT total reconciles exactly in JSON and terminal" {
    const expected: u128 = 4 * @as(u128, std.math.maxInt(u64));
    const b = hud.computeBreakdown(wideSample());
    var buf: [4096]u8 = undefined;
    const json = try hud.formatJsonBuf(&buf, .{ .ttft = b });
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{
        .parse_numbers = false,
    });
    defer parsed.deinit();
    const obj = parsed.value.object.get("ttft").?.object;
    const total = try std.fmt.parseInt(u128, obj.get("total_ttft_ns").?.number_string, 10);
    var phases: u128 = 0;
    for ([_][]const u8{ "queue_wait_ns", "cache_restore_ns", "prefill_compute_ns", "first_decode_ns" }) |key| {
        phases += try std.fmt.parseInt(u128, obj.get(key).?.number_string, 10);
    }
    try std.testing.expectEqual(expected, phases);
    try std.testing.expectEqual(phases, total);
    try std.testing.expectEqual(expected, @as(u128, b.total_ttft_ns));
    try std.testing.expect(!b.total_ttft_saturated);
    const line = try hud.formatTerminalBuf(&buf, .{ .ttft = b });
    var want: [128]u8 = undefined;
    const lead = try std.fmt.bufPrint(&want, "TTFT {d:.1}ms ", .{(@as(f64, @floatFromInt(expected)) / 1_000_000.0)});
    try std.testing.expect(std.mem.startsWith(u8, line, lead));
}

test "single wide TTFT sample keeps min mean and max equal" {
    const expected: u128 = 4 * @as(u128, std.math.maxInt(u64));
    var acc = hud.TtftAccumulator{};
    _ = acc.record(wideSample());
    try std.testing.expectEqual(expected, @as(u128, acc.min_total_ttft_ns));
    try std.testing.expectEqual(expected, @as(u128, acc.max_total_ttft_ns));
    const min_ms = hud.nsToMs(acc.min_total_ttft_ns);
    const max_ms = hud.nsToMs(acc.max_total_ttft_ns);
    try std.testing.expectEqual(min_ms, acc.meanTotalTtftMs());
    try std.testing.expectEqual(max_ms, acc.meanTotalTtftMs());
    _ = acc.record(.{ .queue_wait_ns = 1 });
    try std.testing.expect(acc.meanTotalTtftMs() >= hud.nsToMs(acc.min_total_ttft_ns));
    try std.testing.expect(acc.meanTotalTtftMs() <= hud.nsToMs(acc.max_total_ttft_ns));
}

test "wide accumulator summary stays exact through its full sample count" {
    const max_count = std.math.maxInt(u64);
    const total: u128 = 4 * @as(u128, max_count);
    const phase_sum = @as(u128, max_count - 1) * max_count;
    var acc = hud.TtftAccumulator{
        .sample_count = max_count - 1,
        .cum_total_ttft_ns = @as(u192, total) * (max_count - 1),
        .cum_queue_wait_ns = phase_sum,
        .cum_cache_restore_ns = phase_sum,
        .cum_prefill_compute_ns = phase_sum,
        .cum_first_decode_ns = phase_sum,
        .min_total_ttft_ns = total,
        .max_total_ttft_ns = total,
    };
    _ = acc.record(wideSample());
    try std.testing.expectEqual(max_count, acc.sample_count);
    try std.testing.expectEqual(@as(u192, total) * max_count, acc.cum_total_ttft_ns);
    try std.testing.expectEqual(total, acc.meanTotalTtftNs());
    try std.testing.expectEqual(hud.nsToMs(total), acc.meanTotalTtftMs());
    _ = acc.record(.{});
    try std.testing.expectEqual(max_count, acc.sample_count);
    try std.testing.expectEqual(@as(u192, total) * max_count, acc.cum_total_ttft_ns);
    try std.testing.expectEqual(total, acc.min_total_ttft_ns);
    try std.testing.expectEqual(total, acc.max_total_ttft_ns);
    try std.testing.expectEqual(total, acc.meanTotalTtftNs());
    try std.testing.expectEqual(hud.nsToMs(total), acc.meanTotalTtftMs());
    var fractional = hud.TtftAccumulator{};
    _ = fractional.record(.{ .queue_wait_ns = 1 });
    _ = fractional.record(.{ .first_decode_ns = 2 });
    try std.testing.expectEqual(@as(u128, 1), fractional.meanTotalTtftNs());
    try std.testing.expectEqual(@as(f64, 0.0000015), fractional.meanTotalTtftMs());
}

test "mean TTFT in ms stays exact for u192 sums above maxInt(u128) with a remainder" {
    const count: u64 = std.math.maxInt(u64);
    const wide: u128 = 4 * @as(u128, std.math.maxInt(u64));
    var acc = hud.TtftAccumulator{
        .sample_count = count,
        .cum_total_ttft_ns = @as(u192, wide) * count + 1,
        .min_total_ttft_ns = wide,
        .max_total_ttft_ns = wide + 1,
    };
    try std.testing.expect(acc.cum_total_ttft_ns > std.math.maxInt(u128));
    const want = (@as(f64, @floatFromInt(wide)) + 1.0 / @as(f64, @floatFromInt(count))) / 1_000_000.0;
    try std.testing.expectApproxEqRel(want, acc.meanTotalTtftMs(), 1e-15);
    try std.testing.expectEqual(wide, acc.meanTotalTtftNs());
    acc.cum_total_ttft_ns = @as(u192, wide) * count;
    try std.testing.expectEqual(hud.nsToMs(wide), acc.meanTotalTtftMs());
    const empty = hud.TtftAccumulator{};
    try std.testing.expectEqual(@as(f64, 0.0), empty.meanTotalTtftMs());
}

fn invalidUtf8Alloc(gpa: std.mem.Allocator) !void {
    const json = try hud.formatJsonAlloc(gpa, .{
        .model = &@as([128]u8, @splat(0xff)),
        .quant_format = &@as([16]u8, @splat(0xff)),
    });
    defer gpa.free(json);
    _ = try std.unicode.Utf8View.init(json);
}

test "UTF-8 replacement expansion preserves buffer bounds and allocator cleanup" {
    const snap = hud.HudSnapshot{
        .model = &@as([128]u8, @splat(0xff)),
        .quant_format = &@as([16]u8, @splat(0xff)),
    };
    const json = try hud.formatJsonAlloc(std.testing.allocator, snap);
    defer std.testing.allocator.free(json);
    var storage: [4096]u8 = @splat(0xa5);
    for (0..json.len) |cap| {
        try std.testing.expectError(error.NoSpaceLeft, hud.formatJsonBuf(storage[1 .. cap + 1], snap));
        try std.testing.expectEqual(@as(u8, 0xa5), storage[0]);
        try std.testing.expectEqual(@as(u8, 0xa5), storage[cap + 1]);
    }
    try std.testing.expectEqualStrings(json, try hud.formatJsonBuf(storage[1 .. json.len + 1], snap));
    try std.testing.checkAllAllocationFailures(std.testing.allocator, invalidUtf8Alloc, .{});
}
