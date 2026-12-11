//! Drafter key-window planning and the ordered score replay used by its split-grid contract.
const std = @import("std");

pub const window = 2047;
pub const max_rows = 16;
pub const capacity = window + max_rows + 17;
pub const score_stride = window + max_rows;

pub const Window = struct { first: u32, end: u32 };

pub fn keys(position: u32, context_start: u32, block_start: u32, rows: u32) !Window {
    if (rows == 0 or rows > max_rows or context_start > block_start or
        position < block_start or position - block_start >= rows) return error.InvalidDraftWindow;
    const end = std.math.add(u32, block_start, rows) catch return error.InvalidDraftWindow;
    const first = @max(context_start, position -| window);
    if (end - first > score_stride) return error.InvalidDraftWindow;
    return .{ .first = first, .end = end };
}

/// Scores may be computed in parallel; each value update keeps the serial key order.
pub fn replay(scores: []const f32, values: []const f32) !f32 {
    if (scores.len == 0 or scores.len != values.len) return error.InvalidDraftWindow;
    var top: f32 = -std.math.inf(f32);
    var total: f32 = 0;
    var out: f32 = 0;
    for (scores, values) |score, value| {
        const next = @max(top, score);
        const old = @exp(top - next);
        const probability = @exp(score - next);
        total = total * old + probability;
        out = out * old + probability * value;
        top = next;
    }
    return out / total;
}

test "drafter attention: ring wrap and every block row preserve the visible key window" {
    for ([_]u32{ 0, 31, 2047, 2080, 8192, 32768 }) |base| {
        for (1..max_rows + 1) |rows| for (0..rows) |r| {
            const pos = base + @as(u32, @intCast(r));
            const w = try keys(pos, 0, base, @intCast(rows));
            try std.testing.expectEqual(@max(@as(u32, 0), pos -| window), w.first);
            try std.testing.expectEqual(base + rows, w.end);
            try std.testing.expect(w.end - w.first <= score_stride);
        };
    }
    try std.testing.expectError(error.InvalidDraftWindow, keys(0, 0, 0, 0));
    try std.testing.expectError(error.InvalidDraftWindow, keys(0, 1, 0, 1));
    try std.testing.expectError(error.InvalidDraftWindow, keys(8, 0, 9, 1));
    try std.testing.expectError(error.InvalidDraftWindow, keys(std.math.maxInt(u32), 0, std.math.maxInt(u32), 1));
}

test "drafter attention: a fixed partial-sum merge still loses serial bits" {
    const scores = [_]f32{ 0, 0, 0, 0 };
    const values = [_]f32{ 16777216, 1, -16777216, -1 };
    const serial = try replay(&scores, &values);
    const merged = (values[0] + values[1] + (values[2] + values[3])) / 4;
    try std.testing.expectEqual(@as(f32, -0.25), serial);
    try std.testing.expect(@as(u32, @bitCast(serial)) != @as(u32, @bitCast(merged)));
}

test "drafter attention: score staging in any grid order preserves serial bits" {
    var scores: [score_stride]f32 = undefined;
    var values: [score_stride]f32 = undefined;
    var staged: [score_stride]f32 = undefined;
    for (&scores, &values, 0..) |*score, *value, j| {
        score.* = @as(f32, @floatFromInt(j % 19)) / 16 - 0.5;
        value.* = @as(f32, @floatFromInt(j % 41)) - 20;
    }
    for ([_]usize{ 1, 31, 32, 33, 2047, score_stride }) |n| {
        for ([_]usize{ 1, 2, 4, 16, 32 }) |groups| {
            for (0..groups) |group| {
                var j = group;
                while (j < n) : (j += groups) staged[j] = scores[j];
            }
            const want = try replay(scores[0..n], values[0..n]);
            const got = try replay(staged[0..n], values[0..n]);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}
