//! Sampler edge cases and RNG parity, pinned without Metal.
const std = @import("std");
const s = @import("sampler.zig");

const one: u16 = 0x3F80;
const two: u16 = 0x4000;
const three: u16 = 0x4040;
const inf: u16 = 0x7F80;
const nan: u16 = 0x7FC0;

fn expectCands(want: []const s.Cand, got: []const s.Cand) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqual(w.id, g.id);
        try std.testing.expectEqual(@as(u32, @bitCast(w.prob)), @as(u32, @bitCast(g.prob)));
    }
}

test "sampler: zero, negative and NaN temperatures or a non-finite peak return the greedy id" {
    const a = std.testing.allocator;
    var rng = s.Rng.init(7);
    const logits = [_]u16{ one, three, three, two };
    for ([_]f32{ 0.0, -1.0, 1e-7, std.math.nan(f32) }) |t| {
        try std.testing.expectEqual(@as(u32, 1), try s.sampleLogits(a, &logits, 1, 3.0, .{ .temperature = t }, &rng));
    }
    for ([_]f32{ std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) }) |peak| {
        try std.testing.expectEqual(@as(u32, 1), try s.sampleLogits(a, &logits, 1, peak, .{ .temperature = 1.0 }, &rng));
    }
}

test "sampler: empty logits, NaN and infinite entries never become candidates" {
    const a = std.testing.allocator;
    var rng = s.Rng.init(7);
    const hot: s.SamplingParams = .{ .temperature = 1.0 };
    try std.testing.expectEqual(@as(u32, 5), try s.sampleLogits(a, &.{}, 5, 1.0, hot, &rng));
    var d = try s.SparseDist.build(a, &.{ nan, one, inf }, 1, 1.0, hot);
    defer d.deinit(a);
    try expectCands(&.{.{ .id = 1, .prob = 1.0 }}, d.cands.items);
    try std.testing.expectEqual(@as(u32, 5), try s.sampleLogitsWithPenalties(a, &.{}, 5, 1.0, .{ .temperature = 1.0, .presence_penalty = 1.0 }, &rng, &std.AutoHashMap(u32, u32).init(a)));
}

test "sampler: ties take the lowest id, out-of-range top_p is ignored, top_k 1 and min_p above 1 keep the argmax" {
    const a = std.testing.allocator;
    var tie = try s.SparseDist.build(a, &.{ two, two }, 0, 2.0, .{ .temperature = 1.0 });
    defer tie.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), tie.cands.items[0].id);
    try std.testing.expectEqual(@as(u32, 1), tie.cands.items[1].id);

    const logits = [_]u16{ 0, one, two, three };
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

test "sampler: xorshift64* matches reference outputs, seed 0 included" {
    var r42 = s.Rng.init(42);
    for ([_]u64{ 0x56CE4AB7719BA3A0, 0xC841EB53EBBB2DDA, 0xCA466BE0C9980276 }) |want| try std.testing.expectEqual(want, r42.nextU64());
    var r0 = s.Rng.init(0);
    for ([_]u64{ 0x0D83B3E29A21487A, 0x54C44C79F1FE9D67, 0xA845F342007A0E78 }) |want| try std.testing.expectEqual(want, r0.nextU64());
    var f = s.Rng.init(42);
    try std.testing.expectEqual(@as(f32, 0.3390852212905884), f.nextF32());
}
