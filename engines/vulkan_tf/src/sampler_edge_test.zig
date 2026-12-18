//! Sampler edge cases and RNG parity, pinned without a device.
const std = @import("std");
const s = @import("sampler.zig");

fn expectCands(want: []const s.Cand, got: []const s.Cand) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqual(w.id, g.id);
        try std.testing.expectEqual(@as(u32, @bitCast(w.prob)), @as(u32, @bitCast(g.prob)));
    }
}

test "sampler: empty, NaN and infinite logits fall back to the finite argmax" {
    const a = std.testing.allocator;
    var rng = s.Rng.init(7);
    const hot: s.SamplingParams = .{ .temperature = 1.0 };
    try std.testing.expectEqual(@as(u32, 0), try s.sampleF32(a, &.{}, hot, &rng, null));
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    try std.testing.expectEqual(@as(u32, 0), try s.sampleF32(a, &.{ nan, nan }, hot, &rng, null));
    try std.testing.expectEqual(@as(u32, 2), try s.sampleF32(a, &.{ 1.0, inf, 2.0, nan }, .{}, &rng, null));
    try std.testing.expectEqual(@as(u32, 2), s.argmaxBf16(&.{ 0x3F80, 0x7F80, 0x4000, 0x7FC0 }).id);
}

test "sampler: zero, negative and NaN temperatures are greedy and ties take the lowest id" {
    const a = std.testing.allocator;
    var rng = s.Rng.init(7);
    const logits = [_]f32{ 1.0, 3.0, 3.0, 2.0 };
    for ([_]f32{ 0.0, -1.0, 1e-7, std.math.nan(f32) }) |t| {
        try std.testing.expectEqual(@as(u32, 1), try s.sampleF32(a, &logits, .{ .temperature = t }, &rng, null));
    }
    var tie = try s.SparseDist.build(a, &.{ 2.0, 2.0 }, 0, 2.0, .{ .temperature = 1.0 });
    defer tie.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), tie.cands.items[0].id);
    try std.testing.expectEqual(@as(u32, 1), tie.cands.items[1].id);
}

test "sampler: out-of-range top_p is ignored, top_k 1 and min_p above 1 keep the argmax" {
    const a = std.testing.allocator;
    const logits = [_]f32{ 0.0, 1.0, 2.0, 3.0 };
    var full = try s.SparseDist.build(a, &logits, 3, 3.0, .{ .temperature = 1.0 });
    defer full.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), full.cands.items.len);
    for ([_]f32{ std.math.nan(f32), -0.5, 0.0, 1.5 }) |p| {
        var d = try s.SparseDist.build(a, &logits, 3, 3.0, .{ .temperature = 1.0, .top_p = p });
        defer d.deinit(a);
        try expectCands(full.cands.items, d.cands.items);
    }
    for ([_]s.SamplingParams{ .{ .temperature = 1.0, .top_k = 1 }, .{ .temperature = 1.0, .min_p = 2.0 } }) |p| {
        var d = try s.SparseDist.build(a, &logits, 3, 3.0, p);
        defer d.deinit(a);
        try expectCands(&.{.{ .id = 3, .prob = 1.0 }}, d.cands.items);
    }
}

test "sampler: SplitMix64 matches reference outputs, seed 0 included" {
    var r42 = s.Rng.init(42);
    for ([_]u64{ 0xBDD732262FEB6E95, 0x28EFE333B266F103, 0x47526757130F9F52 }) |want| try std.testing.expectEqual(want, r42.nextU64());
    var r0 = s.Rng.init(0);
    for ([_]u64{ 0x6E789E6AA1B965F4, 0x06C45D188009454F, 0xF88BB8A8724C81EC }) |want| try std.testing.expectEqual(want, r0.nextU64());
    var f = s.Rng.init(42);
    try std.testing.expectEqual(@as(f32, 0.7415648698806763), f.nextF32());
}
