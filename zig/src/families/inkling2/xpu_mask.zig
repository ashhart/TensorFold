//! Inkling 2 on the Intel GPU: a row's draw under a structured-output mask, host side, from the capped logits row.
const std = @import("std");
const lanes = @import("lanes");

/// The top_k largest logits among the allowed ids (all if 0, ties to the lower id), a keyed draw among them.
pub fn drawHost(gpa: std.mem.Allocator, logits: []const f32, s: lanes.Sampling, position: u64, mask: []const u32) !u32 {
    var allowed: usize = 0;
    for (logits, 0..) |_, id| allowed += @intFromBool(mask.len == 0 or lanes.grammar.allows(mask, id));
    if (allowed == 0) return error.EmptyTokenMask;
    const k: usize = if (s.top_k == 0) allowed else @min(allowed, s.top_k);
    if (k == allowed) return drawAll(gpa, logits, s, position, mask, allowed);
    const values = try gpa.alloc(f64, k);
    defer gpa.free(values);
    const ids = try gpa.alloc(u64, k);
    defer gpa.free(ids);
    var filled: usize = 0;
    for (logits, 0..) |word, id| {
        if (mask.len != 0 and !lanes.grammar.allows(mask, id)) continue;
        const x: f64 = word;
        if (!std.math.isFinite(x)) return error.NonfiniteLogits;
        if (filled == k and x <= values[k - 1]) continue;
        var at = @min(filled, k - 1);
        while (at > 0 and x > values[at - 1]) : (at -= 1) {
            values[at] = values[at - 1];
            ids[at] = ids[at - 1];
        }
        values[at] = x;
        ids[at] = id;
        filled = @min(filled + 1, k);
    }
    return @intCast(try lanes.sampling.choose(gpa, values, ids, position, s));
}

/// Every allowed id is a candidate: one sort by logit, the lower id first on a tie, not an insertion per id.
fn drawAll(gpa: std.mem.Allocator, logits: []const f32, s: lanes.Sampling, position: u64, mask: []const u32, n: usize) !u32 {
    const ids = try gpa.alloc(u64, n);
    defer gpa.free(ids);
    var at: usize = 0;
    for (logits, 0..) |word, id| {
        if (mask.len != 0 and !lanes.grammar.allows(mask, id)) continue;
        if (!std.math.isFinite(@as(f64, word))) return error.NonfiniteLogits;
        ids[at] = id;
        at += 1;
    }
    std.mem.sort(u64, ids, logits, struct {
        fn before(l: []const f32, x: u64, y: u64) bool {
            return l[x] > l[y] or (l[x] == l[y] and x < y);
        }
    }.before);
    const values = try gpa.alloc(f64, n);
    defer gpa.free(values);
    for (values, ids) |*v, id| v.* = logits[id];
    return @intCast(try lanes.sampling.choose(gpa, values, ids, position, s));
}

/// The row's token under `mask` (empty: none): greedy takes the largest allowed logit, the lower id on a tie.
pub fn pick(gpa: std.mem.Allocator, logits: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
    const t = if (sampling) |s| (if (s.temperature > 0) s else null) else null;
    if (t == null) {
        var best: ?usize = null;
        for (logits, 0..) |x, id| {
            if (mask.len != 0 and !lanes.grammar.allows(mask, id)) continue;
            if (!std.math.isFinite(x)) return error.NonfiniteLogits;
            if (best == null or x > logits[best.?]) best = id;
        }
        return @intCast(best orelse return error.EmptyTokenMask);
    }
    return drawHost(gpa, logits, t.?, position, mask);
}

/// bf16 words as f32 values, for the tests' rows.
fn widen(comptime n: usize, raw: [n]u16) [n]f32 {
    var out: [n]f32 = undefined;
    for (&out, raw) |*o, w| o.* = @bitCast(@as(u32, w) << 16);
    return out;
}

test "xpu mask: greedy takes the largest allowed logit and the lower id on a tie, and an empty mask is refused" {
    const gpa = std.testing.allocator;
    // ids 2, 5 and 9 hold the same logit 3.0 (0x4040); 7 holds a larger one
    var raw: [12]u16 = @splat(0x3f80);
    for ([_]usize{ 2, 5, 9 }) |i| raw[i] = 0x4040;
    raw[7] = 0x4080;
    var mask: [1]u32 = .{(1 << 5) | (1 << 9) | (1 << 3)};
    try std.testing.expectEqual(@as(u32, 5), try pick(gpa, &widen(raw.len, raw), null, 0, &mask));
    mask[0] = (1 << 9) | (1 << 7);
    try std.testing.expectEqual(@as(u32, 7), try pick(gpa, &widen(raw.len, raw), null, 0, &mask));
    mask[0] = 1 << 9;
    try std.testing.expectEqual(@as(u32, 9), try pick(gpa, &widen(raw.len, raw), null, 0, &mask));
    mask[0] = 0;
    try std.testing.expectError(error.EmptyTokenMask, pick(gpa, &widen(raw.len, raw), null, 0, &mask));
    try std.testing.expectEqual(@as(u32, 7), try pick(gpa, &widen(raw.len, raw), null, 0, &.{}));
    try std.testing.expectEqual(@as(u32, 2), try pick(gpa, &widen(7, raw[0..7].*), .{ .seed = 1, .temperature = 0 }, 0, &.{}));
}

test "xpu mask: greedy refuses a non-finite allowed logit as a draw does, and ignores one the mask forbids" {
    const gpa = std.testing.allocator;
    var raw: [12]u16 = @splat(0x3f80);
    raw[4] = 0x7fc0; // NaN
    var mask: [1]u32 = .{(1 << 4) | (1 << 6)};
    try std.testing.expectError(error.NonfiniteLogits, pick(gpa, &widen(raw.len, raw), null, 0, &mask));
    raw[4] = 0x7f80; // +inf
    try std.testing.expectError(error.NonfiniteLogits, pick(gpa, &widen(raw.len, raw), null, 0, &mask));
    try std.testing.expectError(error.NonfiniteLogits, pick(gpa, &widen(raw.len, raw), null, 0, &.{}));
    mask[0] = 1 << 6;
    try std.testing.expectEqual(@as(u32, 6), try pick(gpa, &widen(raw.len, raw), null, 0, &mask));
}

test "xpu mask: a keyed draw stays among the allowed ids and is the same each time" {
    const gpa = std.testing.allocator;
    var raw: [200]u16 = undefined;
    for (&raw, 0..) |*w, i| w.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 17)))) >> 16);
    var mask: [7]u32 = @splat(0);
    for (0..200) |i| if (i % 5 == 1) {
        mask[i / 32] |= @as(u32, 1) << @intCast(i % 32);
    };
    const s: lanes.Sampling = .{ .seed = 37, .temperature = 0.8, .top_k = 8, .top_p = 0.95 };
    for (0..40) |pos| {
        const a = try pick(gpa, &widen(raw.len, raw), s, pos, &mask);
        try std.testing.expect(lanes.grammar.allows(&mask, a));
        try std.testing.expectEqual(a, try pick(gpa, &widen(raw.len, raw), s, pos, &mask));
    }
}

test "xpu mask: a draw over every allowed id is keyed, inside the mask, and fast on a full vocabulary" {
    const gpa = std.testing.allocator;
    const logits = try gpa.alloc(f32, 200_000);
    defer gpa.free(logits);
    for (logits, 0..) |*x, i| x.* = @floatFromInt((i * 7) % 2311);
    const mask = try gpa.alloc(u32, 200_000 / 32 + 1);
    defer gpa.free(mask);
    @memset(mask, 0xAAAA_AAAA);
    const s: lanes.Sampling = .{ .seed = 5, .temperature = 0.9 };
    for (0..4) |pos| {
        const a = try drawHost(gpa, logits, s, pos, mask);
        try std.testing.expect(a % 2 == 1);
        try std.testing.expectEqual(a, try drawHost(gpa, logits, s, pos, mask));
    }
}
