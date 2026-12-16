//! `--parallel` auto, unlimited, 0, 128 and 5000 through the memory planner: measured bytes set the streams.
const std = @import("std");
const plan = @import("low_memory_plan.zig");
const fit = @import("fit_request.zig");
const t = std.testing;

const MiB: u64 = 1 << 20;
const GiB: u64 = 1 << 30;
const checkpoint: [32]u8 = @splat(3);
const stream_bytes = 64 * MiB;
const context: u32 = 4096;

/// A family whose own ceiling is far past 64: each stream's KV 64 MiB, 1 GiB weights, 16 MiB scratch.
const model: plan.Model = .{ .checkpoint = checkpoint, .weight_bytes = GiB, .max_context = context, .max_streams = 8192, .kv = .{ .stream_bytes = stream_bytes }, .scratch = .{ .fixed_bytes = 16 * MiB } };
const limits: fit.Limits = .{ .trained_context = context, .default_context = context, .max_streams = model.max_streams };
const placements = [_]plan.Placement{.{ .name = "resident", .checkpoint = checkpoint, .target = .{ .device = GiB } }};

/// Device bytes that hold `streams` streams and nothing more.
fn room(streams: u64) plan.MeasuredLimits {
    return .{ .device = .{ .limit_bytes = GiB + 16 * MiB + streams * stream_bytes + stream_bytes - 1, .reserve_bytes = 0 } };
}

fn decide(parallel: []const u8, named: bool, measured: plan.MeasuredLimits) !plan.Decision {
    const r = try fit.fromFlags(.{ .context = context, .parallel = parallel, .parallel_named = named });
    return plan.choose(.measured, measured, model, &placements, try fit.resolve(r, limits));
}

test "unbounded fit: auto, unlimited and 0 admit what measured memory holds, past 64 and past 4096" {
    for ([_]u32{ 1, 63, 300, 5000 }) |fits| for ([_][]const u8{ "auto", "unlimited", "0", "UNLIMITED" }) |text| {
        const d = try decide(text, true, room(fits));
        try t.expectEqual(fits, d.admitted.streams);
        try t.expect(d.admitted.fallback.concurrency);
        try t.expectEqual(model.max_streams, d.admitted.request.streams); // the search began at the family's ceiling
        try t.expect(!d.admitted.request.fixed_streams);
    };
    try t.expectEqual(@as(u32, 300), (try decide("auto", false, room(300))).admitted.streams); // omitted: same
}

test "unbounded fit: a named 128 or 5000 is served exactly when it fits and refused by name when it does not" {
    for ([_]u32{ 128, 5000 }) |n| {
        var buf: [8]u8 = undefined;
        const text = try std.fmt.bufPrint(&buf, "{d}", .{n});
        const ok = try decide(text, true, room(n));
        try t.expectEqual(n, ok.admitted.streams);
        try t.expect(ok.admitted.full_service and ok.admitted.request.fixed_streams);
        const short = try decide(text, true, room(n - 1));
        try t.expectEqual(plan.RefusalReason.device_capacity, short.refused.reason);
        try t.expectEqual(n, short.refused.streams); // the count it could not hold, never a smaller one served
        var out: [2048]u8 = undefined;
        var w: std.Io.Writer = .fixed(&out);
        try short.describe(&w);
        try t.expect(std.mem.indexOf(u8, w.buffered(), "\"device_capacity\"") != null);
        try t.expect(std.mem.indexOf(u8, w.buffered(), try std.fmt.bufPrint(&buf, "{d}", .{n})) != null);
    }
}

test "unbounded fit: no room for one stream is a named refusal at one, and counts past the family or u32 are refused" {
    const none = try decide("unlimited", true, .{ .device = .{ .limit_bytes = GiB } });
    try t.expectEqual(plan.RefusalReason.device_capacity, none.refused.reason);
    try t.expectEqual(@as(u32, 1), none.refused.streams);
    try t.expectError(error.TooManyLanes, decide("8193", true, room(9000)));
    for ([_][]const u8{ "-1", "2.5", "4294967296", "1e3", "", "lots" }) |bad| try t.expectError(error.BadParallel, decide(bad, true, room(8)));
}

test "unbounded fit: up to 64 the request resolves as before, an omitted count to the family's ceiling" {
    const small: fit.Limits = .{ .trained_context = context, .default_context = context, .max_streams = 64 };
    for ([_][]const u8{ "auto", "unlimited", "0" }) |text| {
        const r = try fit.resolve(try fit.fromFlags(.{ .parallel = text, .parallel_named = true }), small);
        try t.expectEqual(@as(u32, 64), r.streams);
        try t.expect(!r.fixed_streams);
    }
    for ([_]u32{ 1, 16, 64 }) |n| {
        var buf: [4]u8 = undefined;
        const r = try fit.resolve(try fit.fromFlags(.{ .parallel = try std.fmt.bufPrint(&buf, "{d}", .{n}), .parallel_named = true }), small);
        try t.expectEqual(n, r.streams);
        try t.expect(r.fixed_streams);
    }
    try t.expectEqual(@as(u32, 64), (try fit.resolve(try fit.fromFlags(.{}), small)).streams);
    try t.expectError(error.TooManyLanes, fit.resolve(try fit.fromFlags(.{ .parallel = "65", .parallel_named = true }), small));
}
