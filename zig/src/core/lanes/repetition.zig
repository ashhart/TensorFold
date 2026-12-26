//! Hugging Face repetition processing, once per distinct ID, in FP32 and never rounded back to BF16.
const std = @import("std");

const short_history = 64;
const wide_vocab = 65536;

/// The shared host reference: negative values are multiplied by `factor`, others divided, once per distinct ID.
pub fn apply(a: std.mem.Allocator, values: []f32, factor: f32, ids: []const u32) !void {
    if (!(factor > 0) or !std.math.isFinite(factor)) return error.BadRepetitionPenalty;
    if (factor == 1 or ids.len == 0) return;
    if (ids.len <= short_history and values.len >= wide_vocab and values.len <= std.math.maxInt(u32)) {
        return applyShort(values, factor, ids);
    }
    const words = (values.len + 63) / 64;
    const seen = try a.alloc(u64, words);
    defer a.free(seen);
    @memset(seen, 0);
    for (ids) |id| {
        if (id >= values.len) return error.BadHistoryToken;
        const bit = @as(u64, 1) << @intCast(id % 64);
        if (seen[id / 64] & bit != 0) continue;
        seen[id / 64] |= bit;
        adjust(&values[id], factor);
    }
}

fn applyShort(values: []f32, factor: f32, ids: []const u32) error{BadHistoryToken}!void {
    const size = 2 * short_history;
    const shift: u5 = @intCast(32 - std.math.log2_int(usize, size));
    var seen: [size]u32 = @splat(0);
    for (ids) |id| {
        if (id >= values.len) return error.BadHistoryToken;
        // One-based keys reserve zero for empty; this table is at most half full.
        const key = id + 1;
        var slot: usize = (id *% 0x9e3779b9) >> shift;
        while (seen[slot] != 0 and seen[slot] != key) slot = (slot + 1) % size;
        if (seen[slot] == key) continue;
        seen[slot] = key;
        adjust(&values[id], factor);
    }
}

fn adjust(value: *f32, factor: f32) void {
    value.* = if (value.* < 0) value.* * factor else value.* / factor;
}

test "repetition: short wide history applies without scratch allocation" {
    const a = std.testing.allocator;
    const values = try a.alloc(f32, wide_vocab);
    defer a.free(values);
    @memset(values, 0.1);
    values[0] = -0.0;
    values[1] = -1.25;
    values[wide_vocab - 1] = 3.5;
    var ids: [short_history + 1]u32 = undefined;
    for (ids[0..60], 0..) |*id, i| id.* = @intCast(i * 967);
    ids[60..64].* = .{ 1, 0, wide_vocab - 1, wide_vocab - 1 };
    ids[64] = 1;
    const factor: f32 = 1.1;
    const expected = try a.dupe(f32, values);
    defer a.free(expected);
    for (ids[0..short_history], 0..) |id, i| {
        if (std.mem.indexOfScalar(u32, ids[0..i], id) != null) continue;
        expected[id] = if (expected[id] < 0) expected[id] * factor else expected[id] / factor;
    }
    var without_scratch = std.heap.FixedBufferAllocator.init(&.{});
    try apply(without_scratch.allocator(), values, factor, ids[0..short_history]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(values));
    try std.testing.expectError(error.OutOfMemory, apply(without_scratch.allocator(), values, factor, &ids));
}

test "repetition: short wide history validates in order" {
    const a = std.testing.allocator;
    const values = try a.alloc(f32, wide_vocab);
    defer a.free(values);
    @memset(values, 5.0);
    try std.testing.expectError(error.BadHistoryToken, apply(a, values, 2, &.{ 1, wide_vocab, 2 }));
    try std.testing.expectEqual(@as(f32, 2.5), values[1]);
    try std.testing.expectEqual(@as(f32, 5), values[2]);
}

test "repetition: sign, zero, duplicates, prompt-only IDs and identity" {
    var values = [_]f32{ 1.5, -2, 0, -0.0, 4 };
    try apply(std.testing.allocator, &values, 1.1, &.{ 0, 0, 1, 2 });
    try std.testing.expectEqual(@as(f32, 1.5) / @as(f32, 1.1), values[0]);
    try std.testing.expectEqual(@as(f32, -2) * @as(f32, 1.1), values[1]);
    try std.testing.expectEqual(@as(f32, 0), values[2]);
    try std.testing.expect(std.math.signbit(values[3]));
    try std.testing.expectEqual(@as(f32, 4), values[4]);
    try apply(std.testing.allocator, &values, 1, &.{});
    try std.testing.expectEqual(@as(f32, 1.5) / @as(f32, 1.1), values[0]);
    try std.testing.expectError(error.BadHistoryToken, apply(std.testing.allocator, &values, 1.1, &.{5}));
    try std.testing.expectError(error.BadRepetitionPenalty, apply(std.testing.allocator, &values, 0, &.{}));
    try std.testing.expectError(error.BadRepetitionPenalty, apply(std.testing.allocator, &values, std.math.nan(f32), &.{}));
}

test "repetition: factors above and below one keep FP32 division and multiplication" {
    var values = [_]f32{ 1.0, -1.0, 0.1 };
    try apply(std.testing.allocator, &values, 0.9, &.{ 0, 1, 2 });
    try std.testing.expectEqual(@as(f32, 1.0) / @as(f32, 0.9), values[0]);
    try std.testing.expectEqual(@as(f32, -1.0) * @as(f32, 0.9), values[1]);
    try std.testing.expectEqual(@as(f32, 0.1) / @as(f32, 0.9), values[2]);
    var back = [_]f32{ 1.1, -1.1 };
    try apply(std.testing.allocator, &back, 1.1, &.{ 0, 1 });
    try std.testing.expectEqual(@as(f32, 1.1) / @as(f32, 1.1), back[0]);
    try std.testing.expectEqual(@as(f32, -1.1) * @as(f32, 1.1), back[1]);
}

test "repetition: the transformed value is the FP32 quotient, not a BF16 round trip" {
    var values = [_]f32{1.0};
    try apply(std.testing.allocator, &values, 1.1, &.{0});
    const exact = @as(f32, 1.0) / @as(f32, 1.1);
    try std.testing.expectEqual(exact, values[0]);
    const rounded: f32 = @bitCast(@as(u32, @bitCast(exact)) & 0xffff0000);
    try std.testing.expect(rounded != values[0]);
}

test "repetition: the transformed FP32 values drive greedy and keyed selection" {
    var values = [_]f32{ 1.0, -2.0 };
    try apply(std.testing.allocator, &values, 1.1, &.{ 0, 1 });
    try std.testing.expect(values[0] > values[1]);
    const ids = [_]u64{ 0, 1 };
    const wide = [_]f64{ values[0], values[1] };
    try std.testing.expectEqual(@as(u64, 0), try @import("sampling.zig").choose(std.testing.allocator, &wide, &ids, 7, .{ .seed = 1, .temperature = 0 }));
    const one = try @import("sampling.zig").choose(std.testing.allocator, &wide, &ids, 7, .{ .seed = 1, .temperature = 0.5, .top_k = 1 });
    try std.testing.expectEqual(@as(u64, 0), one);
}
